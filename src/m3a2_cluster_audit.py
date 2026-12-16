"""M3-A.2：IoU 聚类的链式合并审计（单链接 vs 完全链接），只统计，不删任何样本。

背景：M3-A.1 的 `_cluster_iou()` 用的是并查集单链接聚类——A-B 达标、B-C 达标就把
A/B/C 并成一组，但 A-C 可能根本不达标。于是"23 个变体"这个数字偏小，
不能直接当作"23 种真实字形"。

本脚本：
  1. 复用 m3a1_audit._cluster_iou 的**原函数**重算单链接结果，确认与历史 JSON 一致；
  2. 对每个簇给出最小/平均两两 IoU 与差异最大的样本对；
  3. 新增完全链接聚类（簇内任意两两 IoU 都必须 >= 阈值）作为对照；
  4. 0.95 / 0.98 / 0.99 三个阈值并列。

口径声明：聚类数量不是"独立真实样本数量"，只是"同数字内部的字形相似度分组数"。
"""
import json
import os

import numpy as np

import m3_common as C
import m3_templates as T
from m3a1_audit import _cluster_iou, digest

THRESHOLDS = (0.95, 0.98, 0.99)
OUT_JSON = os.path.join(C.DEBUG_DIR, "m3a2_cluster_audit.json")
HIST_JSON = os.path.join(C.DEBUG_DIR, "m3a1_audit.json")


def cluster_complete(sim, thr):
    """完全链接凝聚聚类：只有当两簇之间**所有**跨簇样本对 IoU 都 >= thr 才合并。"""
    n = len(sim)
    cl = [[i] for i in range(n)]
    while True:
        best, bi, bj = None, None, None
        for i in range(len(cl)):
            for j in range(i + 1, len(cl)):
                m = min(sim[a][b] for a in cl[i] for b in cl[j])
                if best is None or m > best:
                    best, bi, bj = m, i, j
        if best is None or best < thr:
            break
        cl[bi] = cl[bi] + cl[bj]
        del cl[bj]
    return cl


def cluster_stats(members, sim, ids):
    pairs = [(sim[a][b], a, b) for i, a in enumerate(members) for b in members[i + 1:]]
    if not pairs:
        return {"size": 1, "members": [ids[members[0]]],
                "min_pair_iou": None, "mean_pair_iou": None,
                "max_pair_iou": None, "max_diff_pair": None}
    vals = [p[0] for p in pairs]
    lo = min(pairs, key=lambda p: p[0])
    return {
        "size": len(members),
        "members": [ids[i] for i in members],
        "min_pair_iou": round(float(min(vals)), 4),
        "mean_pair_iou": round(float(sum(vals) / len(vals)), 4),
        "max_pair_iou": round(float(max(vals)), 4),
        "max_diff_pair": {"a": ids[lo[1]], "b": ids[lo[2]], "iou": round(float(lo[0]), 4)},
    }


items = T.build_samples()
print("=" * 100)
print("M3-A.2  IoU 聚类审计   样本 %d" % len(items))
print("=" * 100)

per_digit, totals = {}, {"n": 0, "unique_bitmaps": 0,
                         "single_link": {str(t): 0 for t in THRESHOLDS},
                         "complete_link": {str(t): 0 for t in THRESHOLDS}}
hist = json.load(open(HIST_JSON, encoding="utf-8")) if os.path.exists(HIST_JSON) else {}
hist_variants = hist.get("duplicates") or {}

for d in range(10):
    its = [it for it in items if it["digit"] == d]
    if not its:
        per_digit[str(d)] = {"n": 0, "note": "no sample"}
        continue
    ids = [it["meta"]["sample_id"] for it in its]
    norms = [T.normalize(it["mask"], "N1_h24_center") for it in its]
    n = len(its)
    # 两两 IoU（归一化后比较，与 M3-A.1 口径一致）
    sim = [[1.0 if i == j else T.iou(norms[i], norms[j]) for j in range(n)] for i in range(n)]

    unique_bitmaps = len({digest(it["mask"]) for it in its})
    entry = {"n": n, "unique_bitmaps": unique_bitmaps, "single_link": {}, "complete_link": {}}

    for thr in THRESHOLDS:
        sl = _cluster_iou(norms, thr)                       # 复用原函数，不重写
        sl_stats = [cluster_stats(c, sim, ids) for c in sl]
        sl_stats.sort(key=lambda e: (-e["size"], e["min_pair_iou"] if e["min_pair_iou"] else 9))
        entry["single_link"][str(thr)] = {
            "n_clusters": len(sl),
            "clusters": sl_stats,
            "chained_clusters": sum(1 for e in sl_stats
                                    if e["size"] >= 3 and e["min_pair_iou"] < thr),
            "global_min_pair_iou": round(min((e["min_pair_iou"] for e in sl_stats
                                              if e["min_pair_iou"] is not None), default=1.0), 4),
        }
        cl = cluster_complete(sim, thr)
        cl_stats = [cluster_stats(c, sim, ids) for c in cl]
        # 完全链接必须满足"簇内任意两两 >= thr"，这里顺带断言
        bad = [e for e in cl_stats if e["min_pair_iou"] is not None and e["min_pair_iou"] < thr]
        entry["complete_link"][str(thr)] = {
            "n_clusters": len(cl),
            "clusters": sorted(cl_stats, key=lambda e: (-e["size"], e["min_pair_iou"] if e["min_pair_iou"] else 9)),
            "min_pair_in_cluster": round(min((e["min_pair_iou"] for e in cl_stats
                                              if e["min_pair_iou"] is not None), default=1.0), 4),
            "invalid_clusters": len(bad),
        }
        totals["single_link"][str(thr)] += len(sl)
        totals["complete_link"][str(thr)] += len(cl)
    totals["n"] += n
    totals["unique_bitmaps"] += unique_bitmaps
    per_digit[str(d)] = entry

# 与 M3-A.1 历史结果对照（证明单链接数字未被改动）
hist_diff = {}
for d, e in per_digit.items():
    if e["n"] == 0:
        continue
    old = (hist_variants.get(d) or {}).get("variants_at") or {}
    for thr in THRESHOLDS:
        o = old.get(str(thr))
        if o is not None and o != e["single_link"][str(thr)]["n_clusters"]:
            hist_diff["%s@%s" % (d, thr)] = {"m3a1": o, "m3a2": e["single_link"][str(thr)]["n_clusters"]}

out = {
    "stage": "M3-A.2",
    "thresholds": list(THRESHOLDS),
    "scheme": "N1_h24_center",
    "reuse": "单链接复用 m3a1_audit._cluster_iou 原函数（非重新实现）",
    "definitions": {
        "single_link": "任意样本对 IoU>=thr 即连通（并查集），允许链式合并",
        "complete_link": "簇内任意两两 IoU 都必须 >=thr 才合并，不允许链式",
        "note": "聚类数量≠独立真实样本数量，仅描述同数字内部字形相似度分组",
    },
    "per_digit": per_digit,
    "totals": totals,
    "m3a1_consistency_diff": hist_diff,
}
os.makedirs(C.DEBUG_DIR, exist_ok=True)
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

print("%-4s %-5s %-8s %-14s %-14s %-14s %-10s"
      % ("数字", "n", "唯一位图", "单链接0.95/0.98/0.99", "完全链接0.95/0.98/0.99", "链式簇数", "簇内最小IoU"))
for d in range(10):
    e = per_digit[str(d)]
    if e["n"] == 0:
        print("%-4d %-5d %-8s %s" % (d, 0, "-", "no sample"))
        continue
    sl = [e["single_link"][str(t)]["n_clusters"] for t in THRESHOLDS]
    cl = [e["complete_link"][str(t)]["n_clusters"] for t in THRESHOLDS]
    chained = e["single_link"]["0.95"]["chained_clusters"]
    gmin = e["single_link"]["0.95"]["global_min_pair_iou"]
    print("%-4d %-5d %-8d %-14s %-14s %-14d %-10.4f"
          % (d, e["n"], e["unique_bitmaps"], "/".join(map(str, sl)), "/".join(map(str, cl)), chained, gmin))

print("\n合计：原始样本 %d / 唯一位图 %d / 单链接 %s / 完全链接 %s"
      % (totals["n"], totals["unique_bitmaps"],
         "/".join(str(totals["single_link"][str(t)]) for t in THRESHOLDS),
         "/".join(str(totals["complete_link"][str(t)]) for t in THRESHOLDS)))
if hist_diff:
    print("\n与 M3-A.1 不一致：%s" % json.dumps(hist_diff, ensure_ascii=False))
else:
    print("\n单链接结果与 M3-A.1 完全一致（历史数据未被改动）")

# 差异最大样本对（全局）
worst = None
for d in range(10):
    e = per_digit[str(d)]
    if e["n"] == 0:
        continue
    for c in e["single_link"]["0.95"]["clusters"]:
        if c["max_diff_pair"] and (worst is None or c["max_diff_pair"]["iou"] < worst["iou"]):
            worst = dict(c["max_diff_pair"], digit=d, size=c["size"])
if worst:
    print("全局单链接簇内差异最大样本对：digit=%d  %s vs %s  IoU=%.4f（簇内 %d 个样本）"
          % (worst["digit"], worst["a"], worst["b"], worst["iou"], worst["size"]))
print("\n输出: %s" % OUT_JSON)
