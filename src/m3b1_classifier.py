"""M3-B.1：最小可解释分类器原型 —— N1 归一化图上的 1-NN 基线。

纪律（本脚本只读取，不修改任何冻结模块 / 模板 / 划分）：
  * 只用 N1 归一化（`N1_h24_center`），不改归一化实现
  * 只用 1-NN，三种可解释距离：Hamming / IoU / 欧氏（均在 32×32 二值图上）
  * A 组划分取自 `debug/m3/m3a2_groupkfold.json`
  * B 组划分取自 `debug/m3/m3a2_2_variant_groupkfold.json`
  * 每折独立建训练集，测试只与当前折的训练样本比较；最近邻必须可追溯到具体 sample_id
  * 不训练模板、不做参数搜索、不用测试标签定阈值
  * 0/9 强制 UNKNOWN；6/7/8 只诊断，不进正式指标；derived 不参与

运行：python m3b1_classifier.py
"""
import hashlib
import json
import os

import cv2
import numpy as np

import m3_common as C
import m3_templates as T
import m3b1_metrics as M

OUT = os.path.join(C.DEBUG_DIR, "m3b1_results.json")
ERR_PNG = os.path.join(C.DEBUG_DIR, "m3b1_errors.png")
A_JSON = os.path.join(C.DEBUG_DIR, "m3a2_groupkfold.json")
B_JSON = os.path.join(C.DEBUG_DIR, "m3a2_2_variant_groupkfold.json")

K = 5
FORMAL = [1, 2, 3, 4, 5]
DIAG = [6, 7, 8]
FORCED = [0, 9]
METRICS = ["hamming", "iou", "euclidean"]
LABEL_OF_METRIC = {"hamming": "Hamming（异或像素占比）",
                   "iou": "IoU 距离（1 - 交并比）",
                   "euclidean": "归一化欧氏（L2 / √N）"}
SWEEP = [round(0.02 * i, 2) for i in range(1, 21)]   # 只作诊断曲线，不据此调参
SEED = 0                                             # 1-NN 无随机过程，固定记录


def role_of(d):
    if d in FORMAL:
        return "formal"
    if d in DIAG:
        return "diagnostic_only"
    if d in FORCED:
        return "forced_unknown"
    return "other"


def full_sha(mask):
    h = hashlib.sha256()
    h.update(("%d,%d" % mask.shape).encode())
    h.update(np.ascontiguousarray(mask.astype(np.uint8)).tobytes())
    return h.hexdigest()


def plate_key(meta):
    return "%s%02d" % ("R" if meta["plate_kind"] == "row" else "C", meta["plate_index"])


# ---------------------------------------------------------------- 数据审计
items = T.build_samples()
indep = [it for it in items if it["meta"]["provenance"] == "S16_independent"]
derived = [it for it in items if it["meta"]["provenance"] != "S16_independent"]
by_id = {it["meta"]["sample_id"]: it for it in items}
ids = [it["meta"]["sample_id"] for it in indep]
digit = {it["meta"]["sample_id"]: int(it["digit"]) for it in indep}
digit_all = {it["meta"]["sample_id"]: int(it["digit"]) for it in items}
sha = {it["meta"]["sample_id"]: full_sha(it["mask"]) for it in indep}
plate = {it["meta"]["sample_id"]: plate_key(it["meta"]) for it in indep}
prov = {it["meta"]["sample_id"]: it["meta"]["provenance"] for it in indep}

print("=" * 96)
print("M3-B.1 最小可解释分类器原型（1-NN on N1_h24_center）")
print("=" * 96)
print("模板总数 %d｜正式参与 %d（S16_independent）｜排除 %d" % (len(items), len(indep), len(derived)))
for it in derived:
    print("  排除：%s（provenance=%s，digit=%d）" % (it["meta"]["sample_id"],
                                                 it["meta"]["provenance"], int(it["digit"])))
prov_dist = {}
for sid in ids:
    prov_dist[prov[sid]] = prov_dist.get(prov[sid], 0) + 1
print("provenance 分布：%s" % json.dumps(prov_dist, ensure_ascii=False))
print("每数字样本数（正式 1~5 / 诊断 6~8 / 无 0/9）：")
for d in range(10):
    n = sum(1 for sid in ids if digit[sid] == d)
    print("  %d: %2d 份  role=%s" % (d, n, role_of(d)))
n_formal = sum(1 for sid in ids if digit[sid] in FORMAL)
print("正式样本合计 %d" % n_formal)

# ---------------------------------------------------------------- N1 归一化
px = {}
for sid in ids:
    nrm = T.normalize(by_id[sid]["mask"], "N1_h24_center")
    px[sid] = (nrm > 0).astype(np.float32)
print("\nN1 归一化：scheme=N1_h24_center，CANVAS=%d，TARGET=%d，每份 %s float 0/1"
      % (T.CANVAS, T.TARGET, px[ids[0]].shape))


# ---------------------------------------------------------------- 距离
def d_hamming(a, b):
    return float(np.mean(a != b))


def d_iou(a, b):
    inter = float(np.sum(a * b))
    union = float(np.sum(a) + np.sum(b) - inter)
    return 1.0 - (inter / union if union else 0.0)


def d_euclid(a, b):
    return float(np.sqrt(np.sum((a - b) ** 2)) / np.sqrt(a.size))


D_FN = {"hamming": d_hamming, "iou": d_iou, "euclidean": d_euclid}
D = {}
for m in METRICS:
    mat = np.zeros((len(ids), len(ids)), dtype=np.float64)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            v = D_FN[m](px[ids[i]], px[ids[j]])
            mat[i, j] = mat[j, i] = v
    D[m] = mat
idx_of = {sid: i for i, sid in enumerate(ids)}

# ---------------------------------------------------------------- 划分
A = json.load(open(A_JSON, encoding="utf-8"))
B = json.load(open(B_JSON, encoding="utf-8"))
SPLIT_SRC = {"A": A, "B": B}


def split_from_json(name, js):
    """从已验收 JSON 还原 fold_of / test / train，并核对 test_idx（A 组含索引）。"""
    fold_of = {sid: int(js["sample_to_fold"][sid]) for sid in ids}
    test = {f: [sid for sid in ids if fold_of[sid] == f] for f in range(K)}
    train = {f: [sid for sid in ids if fold_of[sid] != f] for f in range(K)}
    if name == "A":
        for entry in js["folds"]:
            f = entry["fold"]
            expect = {ids[j] for j in entry["test_idx"]}
            if expect != set(test[f]):
                raise AssertionError("A 组 fold%d 的 test_idx 与 sample_to_fold 不一致" % f)
    else:
        for f in range(K):
            if set(js["folds"][str(f)]["test_samples"]) != set(test[f]):
                raise AssertionError("B 组 fold%d 的 test_samples 与 sample_to_fold 不一致" % f)
    return {"fold_of": fold_of, "test": test, "train": train}


SPLITS = {name: split_from_json(name, js) for name, js in SPLIT_SRC.items()}
for name in ("A", "B"):
    s = SPLITS[name]
    print("\n%s 组划分：%s" % (name, "板级 GroupKFold" if name == "A" else "SHA256 位图组 GroupKFold"))
    for f in range(K):
        print("  fold%d 测试 %2d / 训练 %2d" % (f, len(s["test"][f]), len(s["train"][f])))


# ---------------------------------------------------------------- 断言（可被负测试调用）
def assert_ids_in_scope(scope_ids):
    bad = [sid for sid in scope_ids if prov.get(sid) != "S16_independent" or sid not in prov]
    if bad:
        raise AssertionError("非 S16_independent 样本进入划分：%s" % bad)


def assert_no_forced(formal_test):
    bad = [sid for sid in formal_test if digit_all.get(sid) in FORCED]
    if bad:
        raise AssertionError("0/9 进入正式分类：%s" % bad)


def assert_no_diag_in_formal(formal_test):
    bad = [sid for sid in formal_test if digit_all.get(sid) in DIAG]
    if bad:
        raise AssertionError("6/7/8 进入正式指标：%s" % bad)


def assert_once(split):
    cnt = {sid: 0 for sid in split["fold_of"]}
    for f in range(K):
        for sid in split["test"][f]:
            cnt[sid] += 1
    bad = [sid for sid, v in cnt.items() if v != 1]
    if bad:
        raise AssertionError("测试集样本次数不为 1：%s" % bad)


def assert_disjoint(split):
    for f in range(K):
        both = set(split["test"][f]) & set(split["train"][f])
        if both:
            raise AssertionError("fold%d 训练/测试交集：%s" % (f, sorted(both)))


def assert_sha_no_cross(split):
    for f in range(K):
        tr = {sha[s] for s in split["train"][f]}
        te = {sha[s] for s in split["test"][f]}
        if tr & te:
            raise AssertionError("fold%d 同一位图跨训练/测试：%d 组" % (f, len(tr & te)))


def assert_plate_no_cross(split):
    for f in range(K):
        tr = {plate[s] for s in split["train"][f]}
        te = {plate[s] for s in split["test"][f]}
        if tr & te:
            raise AssertionError("fold%d 同板跨训练/测试：%s" % (f, sorted(tr & te)))


def assert_nn_in_train(preds):
    bad = [p for p in preds if p["nearest_train_sample_id"] not in p["train_ids"]]
    if bad:
        raise AssertionError("最近邻不在当前折训练集：%d 条" % len(bad))


def assert_split_matches_json(name, split):
    js = SPLIT_SRC[name]
    src = {k: int(v) for k, v in js["sample_to_fold"].items()}
    if src != split["fold_of"]:
        raise AssertionError("%s 组 sample_to_fold 与已验收 JSON 不一致" % name)


# ---------------------------------------------------------------- 1-NN
train_formal_of = {}
for name in ("A", "B"):
    for f in range(K):
        train_formal_of[(name, f)] = [s for s in SPLITS[name]["train"][f] if digit[s] in FORMAL]


def knn_predict(name, metric):
    mat = D[metric]
    rows = []
    for f in range(K):
        te = SPLITS[name]["test"][f]
        tr = train_formal_of[(name, f)]
        for sid in te:
            i = idx_of[sid]
            cols = [idx_of[t] for t in tr]
            dv = mat[i, cols]
            order = np.argsort(dv, kind="stable")
            best = int(order[0])
            d1 = float(dv[best])
            near = tr[best]
            # 第二近邻：来自与 top1 不同类别的最近样本（同类第二近邻对判类没有信息）
            alt = None
            for k in order[1:]:
                if digit[tr[int(k)]] != digit[near]:
                    alt = int(k)
                    break
            d2 = float(dv[alt]) if alt is not None else None
            sec = tr[alt] if alt is not None else None
            rows.append({
                "split_type": name,
                "metric": metric,
                "fold": f,
                "sample_id": sid,
                "true_label": int(digit[sid]),
                "role": role_of(digit[sid]),
                "predicted_label": int(digit[near]),
                "nearest_train_sample_id": near,
                "nearest_distance": round(d1, 6),
                "second_nearest_label": int(digit[sec]) if sec else None,
                "second_nearest_sample_id": sec,
                "second_nearest_distance": round(d2, 6) if d2 is not None else None,
                "margin_d2_minus_d1": round(d2 - d1, 6) if d2 is not None else None,
                "train_ids": tr,
            })
    return rows


ALL_PREDS = {}
for name in ("A", "B"):
    for m in METRICS:
        ALL_PREDS[(name, m)] = knn_predict(name, m)


# ---------------------------------------------------------------- 阈值（只用训练集）
def train_threshold(name, metric, q=0.90):
    """在每折训练集内部做 leave-one-out，取最近异样本距离的 q 分位。

    只用训练样本与训练标签，不接触任何测试标签。
    """
    mat = D[metric]
    thr = {}
    loo_vals = {}
    for f in range(K):
        tr = train_formal_of[(name, f)]
        cols = [idx_of[t] for t in tr]
        sub = mat[np.ix_(cols, cols)]
        np.fill_diagonal(sub, np.inf)
        v = sub.min(axis=1)
        loo_vals[f] = [float(x) for x in v]
        thr[f] = float(M.percentile(loo_vals[f], q))
    return thr, loo_vals


THR = {}
LOO = {}
for name in ("A", "B"):
    for m in METRICS:
        THR[(name, m)], LOO[(name, m)] = train_threshold(name, m)


# ---------------------------------------------------------------- 指标
def evaluate(name, metric):
    preds = ALL_PREDS[(name, metric)]
    formal = [p for p in preds if p["true_label"] in FORMAL]
    diag = [p for p in preds if p["true_label"] in DIAG]
    yt = [p["true_label"] for p in formal]
    yp = [p["predicted_label"] for p in formal]
    cm = M.confusion(yt, yp, FORMAL)
    prf = M.prf(cm, FORMAL)
    per_fold = {}
    for f in range(K):
        fp = [p for p in formal if p["fold"] == f]
        per_fold[str(f)] = {
            "n_test": len(fp),
            "accuracy": M.accuracy([p["true_label"] for p in fp], [p["predicted_label"] for p in fp]),
            "per_digit_n": {str(d): sum(1 for p in fp if p["true_label"] == d) for d in FORMAL},
            "per_digit_ok": {str(d): sum(1 for p in fp if p["true_label"] == d and p["predicted_label"] == d)
                             for d in FORMAL},
        }
    # UNKNOWN：自动阈值（训练集内定）只影响覆盖率，不参与上面的准确率
    unk = []
    for p in formal:
        t = THR[(name, metric)][p["fold"]]
        p["auto_threshold"] = round(t, 6)
        p["rejected"] = bool(p["nearest_distance"] > t)
        if p["rejected"]:
            unk.append(p)
    cov = (len(formal) - len(unk)) / len(formal) if formal else None
    acc_cov = M.accuracy([p["true_label"] for p in formal if not p["rejected"]],
                         [p["predicted_label"] for p in formal if not p["rejected"]])
    curve = []
    for t in SWEEP:
        kept = [p for p in formal if p["nearest_distance"] <= t]
        curve.append({"threshold": t, "coverage": round(len(kept) / len(formal), 4) if formal else 0.0,
                      "accuracy_at": M.accuracy([p["true_label"] for p in kept],
                                                [p["predicted_label"] for p in kept]),
                      "n_kept": len(kept)})
    # 正确 / 错误样本的距离与 margin 分布
    cor = [p for p in formal if p["predicted_label"] == p["true_label"]]
    err = [p for p in formal if p["predicted_label"] != p["true_label"]]
    dist_stats = {"correct": M.summary([p["nearest_distance"] for p in cor]),
                  "wrong": M.summary([p["nearest_distance"] for p in err])}
    margin_stats = {"correct": M.summary([p["margin_d2_minus_d1"] for p in cor
                                          if p["margin_d2_minus_d1"] is not None]),
                    "wrong": M.summary([p["margin_d2_minus_d1"] for p in err
                                        if p["margin_d2_minus_d1"] is not None])}
    diag_res = []
    for p in diag:
        diag_res.append({"sample_id": p["sample_id"], "true_label": p["true_label"],
                         "predicted_label": p["predicted_label"], "fold": p["fold"],
                         "nearest_distance": p["nearest_distance"],
                         "correct": p["predicted_label"] == p["true_label"]})
    return {
        "accuracy": M.accuracy(yt, yp),
        "confusion_matrix": cm,
        "labels": FORMAL,
        "per_class": prf["per_class"],
        "macro": prf["macro"],
        "weighted": prf["weighted"],
        "n_formal_test": len(formal),
        "per_fold": per_fold,
        "unknown": {
            "method": "每折训练集 LOO 最近异样本距离的 90 分位（仅训练标签）",
            "thresholds": {str(f): round(THR[(name, metric)][f], 6) for f in range(K)},
            "coverage": round(cov, 4) if cov is not None else None,
            "unknown_rate": round(1 - cov, 4) if cov is not None else None,
            "accuracy_on_covered": acc_cov,
            "n_rejected": len(unk),
            "sweep": curve,
        },
        "distance_stats": dist_stats,
        "margin_stats": margin_stats,
        "exact_copy_in_train": {
            "n": sum(1 for p in formal if p["nearest_distance"] <= 1e-12),
            "rate": round(sum(1 for p in formal if p["nearest_distance"] <= 1e-12) / len(formal), 4)
            if formal else None,
        },
        "diagnostic_only": diag_res,
    }


RESULTS = {name: {m: evaluate(name, m) for m in METRICS} for name in ("A", "B")}

# 数据本身的类间可分性（纯描述，不参与任何训练/选择）
CROSS = {}
for m in METRICS:
    best_f = (None, None, 9e9)
    best_d = (None, None, 9e9)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if digit[ids[i]] == digit[ids[j]]:
                continue
            v = float(D[m][i, j])
            both_formal = digit[ids[i]] in FORMAL and digit[ids[j]] in FORMAL
            if both_formal and v < best_f[2]:
                best_f = (ids[i], ids[j], v)
            if not both_formal and v < best_d[2]:
                best_d = (ids[i], ids[j], v)
    CROSS[m] = {
        "formal_min": {"distance": round(best_f[2], 6), "a": best_f[0], "b": best_f[1],
                       "labels": [int(digit[best_f[0]]), int(digit[best_f[1]])]} if best_f[0] else None,
        "diag_min": {"distance": round(best_d[2], 6), "a": best_d[0], "b": best_d[1],
                     "labels": [int(digit[best_d[0]]), int(digit[best_d[1]])]} if best_d[0] else None,
    }
print("\n全库不同数字之间的最近一对（描述性，不参与训练/选择）：")
for m in METRICS:
    c = CROSS[m]
    print("  %-9s 正式类间最近 %.4f（%s=%d vs %s=%d）｜含 6/7/8 的最近 %.4f（%s=%d vs %s=%d）"
          % (m, c["formal_min"]["distance"], c["formal_min"]["a"], c["formal_min"]["labels"][0],
             c["formal_min"]["b"], c["formal_min"]["labels"][1],
             c["diag_min"]["distance"], c["diag_min"]["a"], c["diag_min"]["labels"][0],
             c["diag_min"]["b"], c["diag_min"]["labels"][1]))

print("\n" + "-" * 96)
for name in ("A", "B"):
    print("%s 组（%s）" % (name, "板级" if name == "A" else "位图组"))
    for m in METRICS:
        r = RESULTS[name][m]
        print("  %-9s 准确率 %.4f  (n=%d)  宏F1 %.4f  加权F1 %.4f  拒识 %.1f%%（覆盖时 %.4f）"
              % (m, r["accuracy"], r["n_formal_test"], r["macro"]["f1"],
                 r["weighted"]["f1"], 100 * r["unknown"]["unknown_rate"],
                 r["unknown"]["accuracy_on_covered"]))
        print("     每类 P/R/F1：" + "  ".join(
            "%d %.2f/%.2f/%.2f" % (d, r["per_class"][str(d)]["precision"],
                                    r["per_class"][str(d)]["recall"],
                                    r["per_class"][str(d)]["f1"]) for d in FORMAL))
        print("     每折准确率：" + "  ".join(
            "f%d %s(%d)" % (f, r["per_fold"][str(f)]["accuracy"], r["per_fold"][str(f)]["n_test"])
            for f in range(K)))

# ---------------------------------------------------------------- 断言执行
checks = []


def chk(name, fn, *a):
    try:
        fn(*a)
        checks.append({"name": name, "pass": True})
    except AssertionError as e:
        checks.append({"name": name, "pass": False, "detail": str(e)})


for name in ("A", "B"):
    s = SPLITS[name]
    chk("%s1 划分与已验收 JSON 完全一致" % name, assert_split_matches_json, name, s)
    chk("%s2 每个测试样本恰好测一次" % name, assert_once, s)
    chk("%s3 每折训练/测试无交集" % name, assert_disjoint, s)
    chk("%s4 划分内无 derived / 非独立样本" % name, assert_ids_in_scope, list(s["fold_of"]))
formal_tests = [p["sample_id"] for name in ("A", "B") for m in METRICS
                for p in ALL_PREDS[(name, m)] if p["true_label"] in FORMAL]
chk("5 0/9 未进入正式分类", assert_no_forced, formal_tests)
chk("6 6/7/8 未进入正式指标", assert_no_diag_in_formal, formal_tests)
chk("7 最近邻均来自当前折训练集", assert_nn_in_train,
    [p for k in ALL_PREDS for p in ALL_PREDS[k]])
chk("8 B 组同一位图不跨训练/测试", assert_sha_no_cross, SPLITS["B"])
chk("9 A 组同一块板不跨训练/测试", assert_plate_no_cross, SPLITS["A"])
chk("10 每折训练集标签只有正式类 1~5",
    lambda: (_ for _ in ()).throw(AssertionError("训练集含非正式类"))
    if any(digit[t] not in FORMAL for name in ("A", "B") for f in range(K)
           for t in train_formal_of[(name, f)]) else None)
chk("11 阈值来源样本均属训练集（无测试标签参与）",
    lambda: (_ for _ in ()).throw(AssertionError("阈值来源含测试样本"))
    if any(t not in SPLITS[name]["train"][f]
           for name in ("A", "B") for f in range(K) for t in train_formal_of[(name, f)])
    else None)

N_FORMAL_TEST = {name: sum(1 for f in range(K) for sid in SPLITS[name]["test"][f]
                           if digit[sid] in FORMAL) for name in ("A", "B")}


def assert_formal_total():
    bad = []
    for name in ("A", "B"):
        n_expect = N_FORMAL_TEST[name]
        for m in METRICS:
            r = RESULTS[name][m]
            total = sum(sum(row) for row in r["confusion_matrix"])
            if r["n_formal_test"] != n_expect or total != n_expect:
                bad.append("%s/%s n=%s total=%s expect=%s" % (name, m, r["n_formal_test"],
                                                              total, n_expect))
    if bad:
        raise AssertionError("正式指标总量不符：" + "; ".join(bad))


def assert_diag_only_in_diag():
    bad = []
    for name in ("A", "B"):
        for m in METRICS:
            n_diag = len(RESULTS[name][m]["diagnostic_only"])
            expect = sum(1 for f in range(K) for sid in SPLITS[name]["test"][f]
                         if digit[sid] in DIAG)
            if n_diag != expect:
                bad.append("%s/%s diag=%d expect=%d" % (name, m, n_diag, expect))
    if bad:
        raise AssertionError("6/7/8 未完整落在 diagnostic_only：" + "; ".join(bad))


chk("12 正式指标总量 = 该折正式测试样本数（无 0/9 无 6/7/8 混入）", assert_formal_total)
chk("13 6/7/8 只出现在 diagnostic_only，且数量与划分一致", assert_diag_only_in_diag)

print("\n断言：%d 项" % len(checks))
n_fail = 0
for c in checks:
    print("  [%s] %s%s" % ("PASS" if c["pass"] else "FAIL", c["name"],
                           "" if c["pass"] else "  | " + c.get("detail", "")))
    n_fail += 0 if c["pass"] else 1

# ---------------------------------------------------------------- 负测试
neg = []


def neg_case(name, fn):
    try:
        fn()
        neg.append({"name": name, "detected": False, "detail": "未报错（断言失效）"})
    except AssertionError as e:
        neg.append({"name": name, "detected": True, "detail": str(e)})


def tamper_leak():
    s = {"fold_of": dict(SPLITS["A"]["fold_of"]),
         "test": {f: list(v) for f, v in SPLITS["A"]["test"].items()},
         "train": {f: list(v) for f, v in SPLITS["A"]["train"].items()}}
    s["train"][0].append(s["test"][0][0])
    assert_disjoint(s)


def tamper_dup():
    s = {"fold_of": dict(SPLITS["A"]["fold_of"]),
         "test": {f: list(v) for f, v in SPLITS["A"]["test"].items()},
         "train": {f: list(v) for f, v in SPLITS["A"]["train"].items()}}
    s["test"][0].append(s["test"][0][0])
    assert_once(s)


def tamper_derived():
    extra = list(SPLITS["B"]["fold_of"]) + [it["meta"]["sample_id"] for it in derived]
    assert_ids_in_scope(extra)


def tamper_sha():
    s = {"fold_of": dict(SPLITS["B"]["fold_of"]),
         "test": {f: list(v) for f, v in SPLITS["B"]["test"].items()},
         "train": {f: list(v) for f, v in SPLITS["B"]["train"].items()}}
    t0 = s["test"][0][0]
    mate = [sid for sid in ids if sha[sid] == sha[t0] and sid != t0]
    if mate:
        s["train"][0].append(mate[0])
    else:
        s["train"][0].append(t0)
    assert_sha_no_cross(s)


def tamper_forced():
    assert_no_forced([it["meta"]["sample_id"] for it in derived] or ["dummy_0"])


def tamper_diag():
    sids = [sid for sid in ids if digit[sid] in DIAG]
    assert_no_diag_in_formal(list(sids))


for nm, fn in (("负1 训练/测试泄漏", tamper_leak),
               ("负2 测试样本重复计入", tamper_dup),
               ("负3 derived 混入", tamper_derived),
               ("负4 B 组同位图跨边界", tamper_sha),
               ("负5 0 进入正式分类", tamper_forced),
               ("负6 6/7/8 进入正式指标", tamper_diag)):
    neg_case(nm, fn)
print("\n负测试：%d 项" % len(neg))
for n in neg:
    print("  [%s] %s  | %s" % ("检出" if n["detected"] else "漏过", n["name"], n["detail"]))
n_neg_fail = sum(1 for n in neg if not n["detected"])

# ---------------------------------------------------------------- 错误可视化
def pick_errors():
    out = []
    for name in ("A", "B"):
        for m in ("iou", "hamming"):
            for p in ALL_PREDS[(name, m)]:
                if p["true_label"] in FORMAL and p["predicted_label"] != p["true_label"]:
                    out.append(p)
    seen = set()
    uniq = []
    for p in out:
        key = (p["split_type"], p["sample_id"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(p)
    return uniq


def render(mask, scale=5):
    m = mask.astype(np.uint8)
    if m.max() <= 1:                      # bool / 0-1 掩膜才乘 255；N1 已是 0/255，再乘会溢出成近黑
        m = m * 255
    h, w = m.shape[:2]
    img = cv2.resize(m, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


ERRS = pick_errors()[:10]
ERR_MODE = "errors"
if not ERRS:
    # 正式类无错误时：先放 6/7/8 的诊断预测（它们必然被判成别的数字），再补最小间隔样本
    ERR_MODE = "diag_plus_margin"
    cand = []
    seen = set()
    for p in ALL_PREDS[("A", "iou")]:
        if p["true_label"] in DIAG and p["predicted_label"] != p["true_label"]:
            cand.append(p)
            seen.add(p["sample_id"])
    marg = []
    for name in ("A", "B"):
        for m in ("iou", "hamming"):
            for p in ALL_PREDS[(name, m)]:
                if p["true_label"] in FORMAL and p["margin_d2_minus_d1"] is not None:
                    key = (name, p["sample_id"])
                    if key in seen:
                        continue
                    seen.add(key)
                    marg.append(p)
    marg.sort(key=lambda p: p["margin_d2_minus_d1"])
    ERRS = cand + marg[:max(0, 10 - len(cand))]
if ERRS:
    rows = len(ERRS)
    CELL, GAP = 180, 12
    TX = 8 + 3 * (CELL + GAP) + 14
    W = TX + 330
    RH = CELL + 52
    canvas = np.zeros((44 + rows * RH, W, 3), np.uint8)
    head = ("ERROR CASES: T=true P=pred" if ERR_MODE == "errors"
            else "DIAG 6/7/8 (never trained) + smallest-margin formal samples")
    cv2.putText(canvas, head, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(canvas, "cell 1 = RAW native | cell 2 = N1 32x32 | cell 3 = nearest train sample",
                (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 160, 200), 1, cv2.LINE_AA)
    for r, p in enumerate(ERRS):
        y0 = 44 + r * RH
        sid = p["sample_id"]
        nrm = T.normalize(by_id[sid]["mask"], "N1_h24_center")
        caps = ["RAW", "N1 32", "NN (%d)" % p["predicted_label"]]
        imgs = [render(by_id[sid]["mask"]), render(nrm), render(by_id[p["nearest_train_sample_id"]]["mask"])]
        for i, (cap, im) in enumerate(zip(caps, imgs)):
            x = 8 + i * (CELL + GAP)
            cv2.rectangle(canvas, (x, y0), (x + CELL, y0 + CELL), (70, 70, 70), 1)
            cv2.putText(canvas, cap, (x + 3, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                        (140, 200, 140), 1, cv2.LINE_AA)
            h, w = im.shape[:2]
            if h > CELL - 22 or w > CELL - 8:
                s = min((CELL - 22) / h, (CELL - 8) / w)
                im = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_NEAREST)
            yy = y0 + 22 + (CELL - 22 - im.shape[0]) // 2
            xx = x + (CELL - im.shape[1]) // 2
            canvas[yy:yy + im.shape[0], xx:xx + im.shape[1]] = im
        t1 = "%s  %s  role=%s" % (p["split_type"], sid.split("_", 1)[1], p["role"])
        t2 = "T=%d  P=%d  d=%.3f  fold=%d" % (p["true_label"], p["predicted_label"],
                                              p["nearest_distance"], p["fold"])
        t3 = "metric=%s  nbr=%s" % (p["metric"], p["nearest_train_sample_id"].split("_", 1)[1])
        t4 = ("margin(d2-d1)=%.3f  d2=%.3f" % (p["margin_d2_minus_d1"], p["second_nearest_distance"])
              if p["margin_d2_minus_d1"] is not None else "margin=n/a")
        for i, t in enumerate((t1, t2, t3, t4)):
            cv2.putText(canvas, t, (TX, y0 + 20 + i * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (220, 220, 220) if i < 2 else (160, 190, 160), 1, cv2.LINE_AA)
    cv2.imwrite(ERR_PNG, canvas)
    print("\n可视化（%s）：%s（%d 例）" % (ERR_MODE, ERR_PNG, len(ERRS)))
else:
    print("\n既无错误样本也无可用 margin 样本，未生成可视化。")

# ---------------------------------------------------------------- 输出
out = {
    "stage": "M3-B.1",
    "config": {
        "normalization": "N1_h24_center",
        "canvas": int(T.CANVAS), "target": int(T.TARGET),
        "classifier": "1-NN（k=1，无参数，无随机过程）",
        "seed": SEED,
        "metrics": {m: LABEL_OF_METRIC[m] for m in METRICS},
        "splits": {"A": "debug/m3/m3a2_groupkfold.json（板级 GroupKFold）",
                   "B": "debug/m3/m3a2_2_variant_groupkfold.json（SHA256 位图组 GroupKFold）"},
        "unknown_rule": "nearest_distance > 每折训练集 LOO 90 分位 则拒识（仅诊断）",
    },
    "data_audit": {
        "n_templates": len(items), "n_input": len(indep),
        "excluded": [{"sample_id": it["meta"]["sample_id"], "provenance": it["meta"]["provenance"],
                      "digit": int(it["digit"]), "reason": "derived_from_glued_block（不得作为独立样本）"}
                     for it in derived],
        "provenance": prov_dist,
        "per_digit": {str(d): sum(1 for sid in ids if digit[sid] == d) for d in range(10)},
        "role_policy": {"formal": [str(d) for d in FORMAL], "diagnostic_only": [str(d) for d in DIAG],
                        "forced_unknown": [str(d) for d in FORCED]},
        "per_sample_role": {sid: role_of(digit[sid]) for sid in ids},
    },
    "splits": {name: {"fold_of": SPLITS[name]["fold_of"], "test": SPLITS[name]["test"],
                      "train": SPLITS[name]["train"],
                      "train_formal": {str(f): train_formal_of[(name, f)] for f in range(K)},
                      "source": out_src} for name, out_src in
               (("A", "debug/m3/m3a2_groupkfold.json"), ("B", "debug/m3/m3a2_2_variant_groupkfold.json"))},
    "results": RESULTS,
    "cross_class_min_distance": CROSS,
    "assertions": checks,
    "assertions_failed": n_fail,
    "negative_tests": neg,
    "negative_tests_missed": n_neg_fail,
    "predictions": {("%s|%s" % k): [{kk: vv for kk, vv in p.items() if kk != "train_ids"} for p in rows]
                    for k, rows in ALL_PREDS.items()},
}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("\n输出：%s" % OUT)
print("断言失败 %d，负测试漏过 %d" % (n_fail, n_neg_fail))
if n_fail or n_neg_fail:
    raise SystemExit(1)


