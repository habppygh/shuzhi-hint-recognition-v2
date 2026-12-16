"""M3-A.2.1：可重复运行的独立验证脚本。

与 M3-A.2 的 `m3a2_verify.py` 相比，本版**不再相信 `m3a2_cluster_audit.json` 里的任何统计数字**：
聚类从 94 份原始模板重新算，两两 IoU 用 numpy 直接算，单链接用 BFS 连通分量，
完全链接用"成员索引数组 + 最大最小跨簇相似度"的矩阵实现——与 audit 的标量循环不是同一条代码路径。

并且自带**篡改负测试**：故意改坏 JSON（改簇数、挪成员、改最小 IoU），验证器必须报警。
只做"读数是否自洽"的检查过不了这一步，这也是本阶段补强的核心。

用法：python m3a2_verify.py     （全部通过返回 0，任一不一致返回 1）
"""
import copy
import json
import os
import sys

import numpy as np
import sklearn
from sklearn.model_selection import GroupKFold

import m3_common as C
import m3_templates as T
from m3a1_audit import digest

FAILS = []
TOTAL = [0]
THRESHOLDS = (0.95, 0.98, 0.99)


def check(name, cond, detail=""):
    TOTAL[0] += 1
    print(("  [PASS] " if cond else "  [FAIL] ") + name + (("  " + detail) if detail else ""))
    if not cond:
        FAILS.append(name)


def plate_key(it):
    m = it["meta"]
    return "%s%02d" % ("R" if m["plate_kind"] == "row" else "C", m["plate_index"])


items = T.build_samples()
indep = [it for it in items if it["meta"]["provenance"] == "S16_independent"]
groups = np.array([plate_key(it) for it in indep])
y = np.array([it["digit"] for it in indep])
X = np.arange(len(indep))
plates = sorted(set(groups.tolist()))

K = 5
print("=" * 96)
print("M3-A.2.1 独立验证   sklearn %s  样本 %d(独立 %d)  板 %d"
      % (sklearn.__version__, len(items), len(indep), len(plates)))
print("=" * 96)

# ================= [1] 划分一致 =================
print("\n[1] GroupKFold 划分与 JSON 一致")
doc = json.load(open(os.path.join(C.DEBUG_DIR, "m3a2_groupkfold.json"), encoding="utf-8"))
gkf = GroupKFold(n_splits=K)
mine = [{"fold": i, "test_plates": sorted({groups[j] for j in te}),
         "test_idx": te.tolist(), "train_idx": tr.tolist()}
        for i, (tr, te) in enumerate(gkf.split(X, y, groups))]
check("JSON 的 sklearn 版本与实际一致", doc["sklearn_version"] == sklearn.__version__,
      "%s == %s" % (doc["sklearn_version"], sklearn.__version__))
check("折数一致", len(doc["folds"]) == K, str(len(doc["folds"])))
check("每折测试板名单一致",
      all(sorted(f["test_plates"]) == m["test_plates"] for f, m in zip(doc["folds"], mine)))
check("每折测试样本索引一致",
      all(sorted(f["test_idx"]) == sorted(m["test_idx"]) for f, m in zip(doc["folds"], mine)))
smf = {}
for f in mine:
    for j in f["test_idx"]:
        smf[indep[j]["meta"]["sample_id"]] = f["fold"]
check("样本->折映射一致", doc["sample_to_fold"] == smf, "共 %d 个样本" % len(smf))

# ================= [2] 六条断言 =================
print("\n[2] 划分断言独立重算")
test_union = sorted({p for m in mine for p in m["test_plates"]})
check("A1 30 板全进测试集", test_union == plates, "%d/%d" % (len(test_union), len(plates)))
occ = {}
for m in mine:
    for p in m["test_plates"]:
        occ[p] = occ.get(p, 0) + 1
check("A2 每板只属一个测试折", len(occ) == len(plates) and all(v == 1 for v in occ.values()))
cnt = {}
for m in mine:
    for j in m["test_idx"]:
        cnt[j] = cnt.get(j, 0) + 1
check("A3 每字符恰好测试一次",
      set(cnt) == set(range(len(indep))) and all(v == 1 for v in cnt.values()),
      "%d/%d" % (len(cnt), len(indep)))
check("A4 训练测试无交集", all(not (set(m["train_idx"]) & set(m["test_idx"])) for m in mine))
check("A5 同板不跨折",
      all(not (set(plate_key(indep[j]) for j in m["train_idx"])
               & set(plate_key(indep[j]) for j in m["test_idx"])) for m in mine))
hard = []
for d in (1, 2, 3, 4, 5):
    for m in mine:
        te = [j for j in m["test_idx"] if indep[j]["digit"] == d]
        tr = [j for j in m["train_idx"] if indep[j]["digit"] == d]
        if te and not tr:
            hard.append((d, m["fold"]))
check("A6 1~5 每个测试折训练折有同类", not hard, str(hard))


# ================= 独立聚类实现 =================
def pairwise_iou(masks):
    """numpy 直接算两两 IoU（不复用 T.iou，避免同一个函数自证）。"""
    n = len(masks)
    flat = [np.asarray(m).reshape(-1) > 0 for m in masks]
    S = np.eye(n, dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = flat[i], flat[j]
            u = int(np.logical_or(a, b).sum())
            S[i, j] = S[j, i] = (float(np.logical_and(a, b).sum()) / u) if u else 0.0
    return S


def single_link_bfs(S, thr):
    """相邻矩阵 + BFS 连通分量（不是并查集）。"""
    n = S.shape[0]
    adj = S >= thr
    seen = [False] * n
    comps = []
    for s in range(n):
        if seen[s]:
            continue
        comp, stack = [], [s]
        seen[s] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in np.nonzero(adj[u])[0]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(int(v))
        comps.append(sorted(comp))
    return comps


def complete_link(S, thr):
    """成员索引数组 + 矩阵取最小跨簇相似度；每次合并"最小跨簇相似度最大且 >= thr"一对。"""
    cl = [[i] for i in range(S.shape[0])]
    while True:
        best, bi, bj = None, None, None
        for i in range(len(cl)):
            for j in range(i + 1, len(cl)):
                m = float(S[np.ix_(cl[i], cl[j])].min())
                if best is None or m > best:
                    best, bi, bj = m, i, j
        if best is None or best < thr:
            break
        cl[bi] = cl[bi] + cl[bj]
        del cl[bj]
    return [sorted(c) for c in cl]


def stats_of(comps, S, ids):
    out = []
    for c in comps:
        if len(c) == 1:
            out.append({"size": 1, "members": frozenset([ids[c[0]]]),
                        "min": None, "mean": None, "max": None})
            continue
        vals = [S[a][b] for i, a in enumerate(c) for b in c[i + 1:]]
        out.append({"size": len(c), "members": frozenset(ids[i] for i in c),
                    "min": round(float(min(vals)), 4),
                    "mean": round(float(sum(vals) / len(vals)), 4),
                    "max": round(float(max(vals)), 4)})
    return out


CACHE = {}
for d in range(10):
    its = [it for it in items if it["digit"] == d]
    if not its:
        continue
    ids = [it["meta"]["sample_id"] for it in its]
    S = pairwise_iou([T.normalize(it["mask"], "N1_h24_center") for it in its])
    CACHE[str(d)] = {
        "ids": ids,
        "S": S,
        "sl": {t: stats_of(single_link_bfs(S, t), S, ids) for t in THRESHOLDS},
        "cl": {t: stats_of(complete_link(S, t), S, ids) for t in THRESHOLDS},
    }


def compare(doc_clu):
    """把独立重算结果与一份聚类 JSON 逐项对照，返回 (单链接差异, 完全链接差异)。"""
    ds, dc = [], []
    for d, e in CACHE.items():
        for thr in THRESHOLDS:
            key = str(thr)
            # 单链接
            js = doc_clu["per_digit"][d]["single_link"][key]
            mine_s = e["sl"][thr]
            if js["n_clusters"] != len(mine_s):
                ds.append("digit%s@%s 簇数 JSON=%d 重算=%d" % (d, thr, js["n_clusters"], len(mine_s)))
            jm = {frozenset(c["members"]) for c in js["clusters"]}
            mm = {s["members"] for s in mine_s}
            if jm != mm:
                ds.append("digit%s@%s 成员划分不符（JSON 多 %d 簇 / 重算多 %d 簇）"
                          % (d, thr, len(jm - mm), len(mm - jm)))
            jstat = {frozenset(c["members"]):
                     (c.get("min_pair_iou"), c.get("mean_pair_iou"), c.get("max_pair_iou"))
                     for c in js["clusters"]}
            for s in mine_s:
                if s["members"] in jstat and jstat[s["members"]] != (s["min"], s["mean"], s["max"]):
                    ds.append("digit%s@%s 簇内统计 JSON=%s 重算=%s"
                              % (d, thr, jstat[s["members"]], (s["min"], s["mean"], s["max"])))
            # 完全链接
            jc = doc_clu["per_digit"][d]["complete_link"][key]
            mine_c = e["cl"][thr]
            if jc["n_clusters"] != len(mine_c):
                dc.append("digit%s@%s 簇数 JSON=%d 重算=%d" % (d, thr, jc["n_clusters"], len(mine_c)))
            jcm = {frozenset(c["members"]) for c in jc["clusters"]}
            mcm = {s["members"] for s in mine_c}
            if jcm != mcm:
                dc.append("digit%s@%s 成员划分不符（JSON 多 %d 簇 / 重算多 %d 簇）"
                          % (d, thr, len(jcm - mcm), len(mcm - jcm)))
            jcstat = {frozenset(c["members"]):
                      (c.get("min_pair_iou"), c.get("mean_pair_iou"), c.get("max_pair_iou"))
                      for c in jc["clusters"]}
            for s in mine_c:
                if s["members"] in jcstat and jcstat[s["members"]] != (s["min"], s["mean"], s["max"]):
                    dc.append("digit%s@%s 簇内统计 JSON=%s 重算=%s"
                              % (d, thr, jcstat[s["members"]], (s["min"], s["mean"], s["max"])))
    return ds, dc


# ================= [3][4] 独立重算对照 =================
print("\n[3][4] 独立重算聚类（自 94 份原始模板起算，不读 JSON 的统计数字）")
clu_doc = json.load(open(os.path.join(C.DEBUG_DIR, "m3a2_cluster_audit.json"), encoding="utf-8"))
ds, dc = compare(clu_doc)
check("单链接：簇数/成员/簇内统计 与 JSON 全一致", not ds, "差异 %d 项" % len(ds))
for x in ds[:20]:
    print("       diff:", x)
check("完全链接：簇数/成员/簇内统计 与 JSON 全一致", not dc, "差异 %d 项" % len(dc))
for x in dc[:20]:
    print("       diff:", x)

tot_sl = {str(t): sum(len(CACHE[d]["sl"][t]) for d in CACHE) for t in THRESHOLDS}
tot_cl = {str(t): sum(len(CACHE[d]["cl"][t]) for d in CACHE) for t in THRESHOLDS}
check("合计口径：单链接 23/35/45", tot_sl == {"0.95": 23, "0.98": 35, "0.99": 45}, str(tot_sl))
check("合计口径：完全链接 29/38/49", tot_cl == {"0.95": 29, "0.98": 38, "0.99": 49}, str(tot_cl))
check("JSON 合计记录一致",
      clu_doc["totals"]["single_link"] == tot_sl and clu_doc["totals"]["complete_link"] == tot_cl)
check("完全链接硬性质：每个簇簇内任意两两 >= 阈值",
      all((s["min"] is None) or (s["min"] >= thr)
          for d in CACHE for thr in THRESHOLDS for s in CACHE[d]["cl"][thr]))

# ================= [5] 篡改负测试 =================
print("\n[5] 篡改负测试（验证器必须能抓到被改坏的 JSON）")
tampered = []


def tamper(label, mutate):
    bad = copy.deepcopy(clu_doc)
    mutate(bad)
    a, b = compare(bad)
    tampered.append((label, len(a) + len(b)))


def t_cluster_count(d):
    d["per_digit"]["2"]["single_link"]["0.95"]["n_clusters"] += 1


def t_move_member(d):
    cs = d["per_digit"]["1"]["single_link"]["0.95"]["clusters"]
    big = max(cs, key=lambda c: c["size"])
    small = min(cs, key=lambda c: c["size"])
    big["members"].pop()
    small["members"].append("11-035706-099_C99_9")


def t_min_iou(d):
    d["per_digit"]["2"]["single_link"]["0.95"]["clusters"][0]["min_pair_iou"] -= 0.02


def t_complete_count(d):
    d["per_digit"]["2"]["complete_link"]["0.95"]["n_clusters"] -= 1


def t_complete_stat(d):
    d["per_digit"]["1"]["complete_link"]["0.98"]["clusters"][0]["mean_pair_iou"] += 0.05


for label, fn in (("改单链接簇数", t_cluster_count), ("挪走一个簇成员", t_move_member),
                  ("改簇内最小 IoU", t_min_iou), ("改完全链接簇数", t_complete_count),
                  ("改完全链接平均 IoU", t_complete_stat)):
    tamper(label, fn)
for label, n in tampered:
    check("篡改可检出：%s" % label, n >= 1, "检出 %d 处差异" % n)

# ================= [6] 历史一致 =================
print("\n[6] 单链接与 M3-A.1 历史一致")
hist = json.load(open(os.path.join(C.DEBUG_DIR, "m3a1_audit.json"), encoding="utf-8"))["duplicates"]
diff_hist = [(d, k) for d in CACHE for k in ("0.95", "0.98", "0.99")
             if hist[d]["variants_at"][k] != clu_doc["per_digit"][d]["single_link"][k]["n_clusters"]]
check("单链接三档与历史逐数字一致", not diff_hist, str(diff_hist))

# ================= [7] 样本完整 =================
print("\n[7] 样本完整性")
check("独立字形 93", len(indep) == 93, str(len(indep)))
check("模板条目 94", len(items) == 94, str(len(items)))
uniq = sum(len({digest(it["mask"]) for it in items if it["digit"] == d}) for d in range(10))
check("唯一位图 63", uniq == 63, str(uniq))

# ================= [8] 模板文件 =================
print("\n[8] 模板库文件完整")
idx = json.load(open(os.path.join(C.TPL_DIR, "index.json"), encoding="utf-8"))
n_json, missing = 0, []
for d in range(10):
    dd = os.path.join(C.TPL_DIR, str(d))
    if not os.path.isdir(dd):
        continue
    for e in idx["digits"].get(str(d), {}).get("samples", []):
        sid = e["sample_id"]
        for suf in ("_src.png", "_bin.png", "_norm.png"):
            if not os.path.exists(os.path.join(dd, sid + suf)):
                missing.append(sid + suf)
        if os.path.exists(os.path.join(dd, sid + ".json")):
            n_json += 1
        else:
            missing.append(sid + ".json")
check("模板四件套齐全（94×4）", not missing, "缺失 %d" % len(missing))
check("样本元数据 94 份", n_json == 94, str(n_json))

print("\n" + "=" * 96)
if FAILS:
    print("自查失败 %d 项：%s" % (len(FAILS), ", ".join(FAILS)))
    sys.exit(1)
print("自查全部通过（%d 项）" % TOTAL[0])
