"""M3-A.2.2：V1 字形变体隔离的数据范围修正。

M3-A.2.1 的 V1 直接用 `items`（94 份，含 derived 0）做 GroupKFold，与
"derived 样本不作为独立真实样本参与分类"的模板来源纪律冲突，且使 V1 的评估对象
范围与 A 组（93 份 S16_independent）不一致。本脚本只重做 V1：

  * 输入仅 S16_independent 的 93 份样本
  * 组 = 原始二值位图的全量 SHA256（same bitmap -> same fold）
  * GroupKFold(5)，与 A 组同参数，但 A 组不动
  * 0/9 不进入正式分类；6/7/8 仅诊断
  * 唯一位图组数量现场重算，不沿用旧 63

只做划分与统计，不训练分类器、不生成准确率。
"""
import hashlib
import json
import os

import numpy as np
import sklearn
from sklearn.model_selection import GroupKFold

import m3_common as C
import m3_templates as T

OUT = os.path.join(C.DEBUG_DIR, "m3a2_2_variant_groupkfold.json")
A_JSON = os.path.join(C.DEBUG_DIR, "m3a2_groupkfold.json")
OLD_JSON = os.path.join(C.DEBUG_DIR, "m3a2_1_leak_v1_all94_superseded.json")
K = 5
FORMAL = [1, 2, 3, 4, 5]
DIAG = [6, 7, 8]
FORCED_UNKNOWN = [0, 9]


def plate_key(meta):
    return "%s%02d" % ("R" if meta["plate_kind"] == "row" else "C", meta["plate_index"])


def full_sha(mask):
    """原始二值位图的全量指纹：形状 + 逐字节。与 M3-A.2.1 同一定义。"""
    h = hashlib.sha256()
    h.update(("%d,%d" % mask.shape).encode())
    h.update(np.ascontiguousarray(mask.astype(np.uint8)).tobytes())
    return h.hexdigest()


items = T.build_samples()
indep = [it for it in items if it["meta"]["provenance"] == "S16_independent"]
derived = [it for it in items if it["meta"]["provenance"] != "S16_independent"]
ids = [it["meta"]["sample_id"] for it in indep]
digits = np.array([int(it["digit"]) for it in indep])
sha = {it["meta"]["sample_id"]: full_sha(it["mask"]) for it in indep}
plates = {it["meta"]["sample_id"]: plate_key(it["meta"]) for it in indep}

A = json.load(open(A_JSON, encoding="utf-8"))
A_ids = set(A["sample_to_fold"].keys())

print("=" * 92)
print("M3-A.2.2  V1 字形变体隔离（数据范围修正后）")
print("=" * 92)
print("全部模板 %d 份；参与 V1 的 S16_independent %d 份；排除 derived %d 份：%s"
      % (len(items), len(indep), len(derived), [it["meta"]["sample_id"] for it in derived]))

# ---- 组 = 唯一原始位图 ----
by_sha = {}
for sid in ids:
    by_sha.setdefault(sha[sid], []).append(sid)
uniq = sorted(by_sha.keys())
gid = {h: k for k, h in enumerate(uniq)}
gvec = np.array([gid[sha[sid]] for sid in ids])
n_groups = len(uniq)
sizes = sorted((len(v) for v in by_sha.values()), reverse=True)
print("唯一位图组：%d 组（现场重算；M3-A.2.1 旧的 63 组含 derived，已作废）" % n_groups)
print("组大小：最大 %d，>1 的组 %d 个，组内样本合计 %d"
      % (sizes[0], sum(1 for s in sizes if s > 1), sum(s for s in sizes if s > 1)))

gkf = GroupKFold(n_splits=K)
splits = [(tr.tolist(), te.tolist()) for tr, te in gkf.split(np.arange(len(ids)), digits, gvec)]

folds = {}
sample_to_fold = {}
for f, (tr, te) in enumerate(splits):
    te_ids = [ids[j] for j in te]
    tr_ids = [ids[j] for j in tr]
    for sid in te_ids:
        sample_to_fold[sid] = f
    by_d = {}
    for sid in te_ids:
        d = int(digits[ids.index(sid)])
        by_d[str(d)] = by_d.get(str(d), 0) + 1
    tr_by_d = {}
    for sid in tr_ids:
        d = int(digits[ids.index(sid)])
        tr_by_d[str(d)] = tr_by_d.get(str(d), 0) + 1
    folds[str(f)] = {
        "n_test": len(te_ids),
        "n_train": len(tr_ids),
        "n_test_plate_shared": sum(1 for s in te_ids if plates[s] in {plates[t] for t in tr_ids}),
        "test_plates": sorted({plates[s] for s in te_ids}),
        "test_bitmap_groups": sorted({sha[s] for s in te_ids}),
        "test_by_digit": dict(sorted(by_d.items(), key=lambda x: int(x[0]))),
        "train_by_digit": dict(sorted(tr_by_d.items(), key=lambda x: int(x[0]))),
        "test_samples": te_ids,
        "train_samples": tr_ids,
    }

print("\n每折：")
print("  %-5s %-6s %-6s %-9s %-30s" % ("fold", "测试", "训练", "同板样本", "测试数字分布"))
for f in range(K):
    e = folds[str(f)]
    ds = " ".join("%s:%d" % (d, n) for d, n in e["test_by_digit"].items())
    print("  %-5d %-6d %-6d %-9d %-30s" % (f, e["n_test"], e["n_train"], e["n_test_plate_shared"], ds))
print("  注：V1 以位图为单位分组，同一块板的样本可能被拆到不同折——这是变体隔离的固有代价，")
print("      与 A 组（板级）恰好相反，所以 A/B 两套折不能互换，也不能混算。")

# ---- 各数字 ----
per_digit = {}
for d in range(10):
    n_total = int((digits == d).sum())
    entry = {"n": n_total, "usable_folds": 0, "per_fold": []}
    for f in range(K):
        n_te = folds[str(f)]["test_by_digit"].get(str(d), 0)
        n_tr = folds[str(f)]["train_by_digit"].get(str(d), 0)
        entry["per_fold"].append({"fold": f, "n_test": n_te, "n_train": n_tr})
        if n_te > 0 and n_tr > 0:
            entry["usable_folds"] += 1
    per_digit[str(d)] = entry
print("\n各数字：")
print("  %-4s %-5s %-10s %-24s" % ("digit", "样本", "可用折", "测试分布 0..4"))
for d in range(10):
    e = per_digit[str(d)]
    dist = ",".join(str(x["n_test"]) for x in e["per_fold"])
    tag = "强制UNKNOWN" if d in FORCED_UNKNOWN else ("仅诊断" if d in DIAG else "")
    print("  %-4d %-5d %-10s %-24s %s" % (d, e["n"], "%d/%d" % (e["usable_folds"], K), dist, tag))

# ---- 旧版对照 ----
old = json.load(open(OLD_JSON, encoding="utf-8"))["variant_isolation"]["V1_exact_bitmap_groupkfold"]
old_folds = old["folds"]
old_usable = old.get("usable_folds", {})
cmp_rows = []
for f in range(K):
    o = old_folds[str(f)]
    n = folds[str(f)]
    cmp_rows.append({
        "fold": f,
        "old_n_test": o["n_test"], "new_n_test": n["n_test"],
        "old_by_digit": {k: v["n_test"] for k, v in o["by_digit"].items()},
        "new_by_digit": n["test_by_digit"],
    })
old_groups = old["n_groups"]
usable_cmp = {}
for d in range(10):
    usable_cmp[str(d)] = {"old": old_usable.get(str(d), 0), "new": per_digit[str(d)]["usable_folds"]}
print("\n旧版（94 份，含 derived 0）vs 新版（93 份）：")
print("  唯一组 %d -> %d" % (old_groups, n_groups))
for r in cmp_rows:
    print("  fold%d 测试 %2d -> %2d   数字 %s  旧 %s"
          % (r["fold"], r["old_n_test"], r["new_n_test"],
             " ".join("%s:%d" % (k, v) for k, v in r["new_by_digit"].items()),
             " ".join("%s:%d" % (k, v) for k, v in r["old_by_digit"].items())))
print("  可用折 old->new：" + "  ".join("%s:%d->%d" % (d, v["old"], v["new"]) for d, v in usable_cmp.items()))
print("  旧版出现 digit=0 的测试样本（derived），新版应全部消失。")

# ---- 断言 ----
checks = []


def chk(name, ok, detail):
    checks.append({"name": name, "pass": bool(ok), "detail": detail})


# A：输入样本集合与 A 组一致
chk("B1 V1 输入样本 ID 集合与 A 组 93 份完全一致",
    set(ids) == A_ids, "交集 %d / V1 %d / A %d" % (len(set(ids) & A_ids), len(ids), len(A_ids)))
# B：无 derived
derived_ids = {it["meta"]["sample_id"] for it in derived}
chk("B2 V1 中不存在 derived_from_glued_block 样本",
    len(set(ids) & derived_ids) == 0 and all(it["meta"]["provenance"] == "S16_independent" for it in indep),
    "derived 样本 %d 份被排除：%s" % (len(derived_ids), sorted(derived_ids)))
chk("B2b 组数不含 derived 位图",
    all(h not in {full_sha(it["mask"]) for it in derived} for h in uniq),
    "唯一组 %d 组，全部来自独立样本" % n_groups)
# C：每个 SHA256 只属于一个测试折
sha_folds = {}
for sid, f in sample_to_fold.items():
    sha_folds.setdefault(sha[sid], set()).add(f)
multi = [h for h, fs in sha_folds.items() if len(fs) > 1]
chk("B3 每个位图指纹只属于一个测试折", len(multi) == 0,
    "指纹数 %d，跨折指纹 %d" % (len(sha_folds), len(multi)))
# D：每个样本恰好一次测试
cnt = {sid: 0 for sid in ids}
for f in range(K):
    for sid in folds[str(f)]["test_samples"]:
        cnt[sid] += 1
chk("B4 每个样本恰好进入一次测试集",
    all(v == 1 for v in cnt.values()), "样本 %d，异常 %d" % (len(ids), sum(1 for v in cnt.values() if v != 1)))
# E：训练/测试互斥
bad = [f for f in range(K) if set(folds[str(f)]["test_samples"]) & set(folds[str(f)]["train_samples"])]
chk("B5 每折训练集与测试集完全互斥", len(bad) == 0, "违规折 %d %s" % (len(bad), bad))
# I：0/9 不进入正式分类
chk("B6 0/9 无正式分类样本（强制 UNKNOWN）",
    per_digit["0"]["n"] == 0 and per_digit["9"]["n"] == 0
    and all(folds[str(f)]["test_by_digit"].get("0", 0) == 0 for f in range(K))
    and all(folds[str(f)]["test_by_digit"].get("9", 0) == 0 for f in range(K)),
    "0 样本 %d，9 样本 %d" % (per_digit["0"]["n"], per_digit["9"]["n"]))
# 6/7/8 诊断属性
chk("B7 6/7/8 标注为仅诊断，不参与正式准确率",
    all(per_digit[str(d)]["n"] <= 1 for d in DIAG),
    "6:%d 7:%d 8:%d" % (per_digit["6"]["n"], per_digit["7"]["n"], per_digit["8"]["n"]))
# 泄漏按构造为 0
leak_cnt = 0
for f in range(K):
    tr_sha = {sha[s] for s in folds[str(f)]["train_samples"]}
    leak_cnt += sum(1 for s in folds[str(f)]["test_samples"] if sha[s] in tr_sha)
chk("B8 同一位图不跨折 => 完全相同副本泄漏为 0", leak_cnt == 0, "泄漏样本 %d" % leak_cnt)
# 正式类别 1~5 每折训练侧有同类（只要有测试）
viol = []
for d in FORMAL:
    for f in range(K):
        e = per_digit[str(d)]["per_fold"][f]
        if e["n_test"] > 0 and e["n_train"] == 0:
            viol.append((d, f))
chk("B9 1~5 每个有效测试折训练侧存在同类", len(viol) == 0, "违规 %d" % len(viol))
# H：与旧版对照，变化必须被记录且方向明确
old_has_zero = any(o["by_digit"].get("0", {}).get("n_test", 0) > 0 for o in old_folds.values())
new_has_zero = any(folds[str(f)]["test_by_digit"].get("0", 0) > 0 for f in range(K))
chk("B10 旧版对照已记录，且旧版 fold4 的 derived 0 已消失",
    old_has_zero and not new_has_zero and old_groups != n_groups,
    "旧版含 0 测试样本 %s；新版含 0 %s；组数 %d->%d" % (old_has_zero, new_has_zero, old_groups, n_groups))

print("\n断言：")
for c in checks:
    print("  [%s] %s  | %s" % ("PASS" if c["pass"] else "FAIL", c["name"], c["detail"]))
n_fail = sum(1 for c in checks if not c["pass"])

out = {
    "stage": "M3-A.2.2",
    "sklearn_version": sklearn.__version__,
    "n_splits": K,
    "group_key": "sha256(shape+bytes) of original binary mask",
    "scope": {
        "n_templates_total": len(items),
        "n_input": len(indep),
        "excluded_derived": sorted(derived_ids),
        "policy": "只用 S16_independent；derived 不进入训练/测试/分组",
    },
    "n_groups": n_groups,
    "group_sizes": {"max": sizes[0], "n_multi": sum(1 for s in sizes if s > 1)},
    "sample_to_fold": sample_to_fold,
    "sample_sha256": sha,
    "sample_plate": plates,
    "folds": folds,
    "per_digit": per_digit,
    "comparison_old_v1": {"old_n_groups": old_groups, "new_n_groups": n_groups,
                          "per_fold": cmp_rows, "usable_folds": usable_cmp},
    "assertions": checks,
    "failed": n_fail,
}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

print("\n断言 %d 项：PASS %d / FAIL %d" % (len(checks), len(checks) - n_fail, n_fail))
print("输出: %s" % OUT)
if n_fail:
    raise SystemExit(1)
