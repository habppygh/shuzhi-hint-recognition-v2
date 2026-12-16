"""M3-A.2.1：跨板重复字形泄漏审计 + 字形变体隔离方案可行性分析。

背景：GroupKFold 用"提示板"作组，解决了**同板泄漏**。但它不解决**跨板重复字形**——
不同板上可能出现逐像素完全相同的字形（已知：`1` 有 10 份完全相同的位图，横跨 C10/C11/C12）。
GroupKFold 把 C10、C11 放进 fold2、C12 放进 fold1，于是 fold1 测试 C12 时，
它的完全相同副本就在训练集里。

本脚本只统计，不改主分组、不删样本、不生成准确率。
"""
import hashlib
import json
import os

import numpy as np
from sklearn.model_selection import GroupKFold

import m3_common as C
import m3_templates as T

OUT = os.path.join(C.DEBUG_DIR, "m3a2_1_leak.json")
K = 5


def plate_key(it):
    m = it["meta"]
    return "%s%02d" % ("R" if m["plate_kind"] == "row" else "C", m["plate_index"])


def full_sha(mask):
    h = hashlib.sha256()
    h.update(("%d,%d" % mask.shape).encode())
    h.update(np.ascontiguousarray(mask.astype(np.uint8)).tobytes())
    return h.hexdigest()


items = T.build_samples()
ids = [it["meta"]["sample_id"] for it in items]
sha = {it["meta"]["sample_id"]: full_sha(it["mask"]) for it in items}
plates_all = [plate_key(it) for it in items]
digits = [it["digit"] for it in items]
prov = [it["meta"]["provenance"] for it in items]

# ---- 当前主分组（独立重算，与 m3a2_groupkfold.json 同源）----
indep_idx = [i for i, p in enumerate(prov) if p == "S16_independent"]
groups = np.array([plates_all[i] for i in indep_idx])
X = np.arange(len(indep_idx))
gkf = GroupKFold(n_splits=K)
fold_of_plate, fold_of_sample = {}, {}
for f, (_, te) in enumerate(gkf.split(X, np.array([digits[i] for i in indep_idx]), groups)):
    for j in te:
        fold_of_plate[plates_all[indep_idx[j]]] = f
    for j in te:
        fold_of_sample[ids[indep_idx[j]]] = f
train_ids_of_fold = {}
for f in range(K):
    train_ids_of_fold[f] = {ids[indep_idx[j]] for j in range(len(indep_idx)) if fold_of_sample[ids[indep_idx[j]]] != f}

print("=" * 100)
print("M3-A.2.1 跨板重复字形泄漏审计   样本 %d（独立 %d）" % (len(items), len(indep_idx)))
print("=" * 100)

# ---- 完全相同位图分组 ----
by_sha = {}
for it in items:
    by_sha.setdefault(sha[it["meta"]["sample_id"]], []).append(it)
exact_groups = []
for h, its in by_sha.items():
    if len(its) >= 2:
        exact_groups.append({
            "sha256": h,
            "digit": its[0]["digit"],
            "n": len(its),
            "plates": sorted({plate_key(x) for x in its}),
            "folds": sorted({fold_of_plate.get(plate_key(x), -1) for x in its}),
            "samples": [x["meta"]["sample_id"] for x in its],
        })
exact_groups.sort(key=lambda g: (-g["n"], g["digit"]))
print("\n完全相同位图组：%d 组（共 %d 份样本）" % (len(exact_groups),
                                                 sum(g["n"] for g in exact_groups)))
for g in exact_groups:
    print("  digit=%d  n=%2d  板=%s  折=%s" % (g["digit"], g["n"],
                                              ",".join(g["plates"]), ",".join(map(str, g["folds"]))))

cross_plate = [g for g in exact_groups if len(g["plates"]) >= 2]
print("\n**跨板**完全相同组：%d 组" % len(cross_plate))
for g in cross_plate:
    plates_s = ",".join(g["plates"])
    folds_s = ",".join(str(x) for x in g["folds"])
    samples_s = ",".join(x.split("_", 1)[1] for x in g["samples"])
    print("  digit=%d  n=%-2d  跨 %-14s 折=%-6s 样本=%s"
          % (g["digit"], g["n"], plates_s, folds_s, samples_s))

# ---- 每折算泄漏 ----
leak = {}
leak_rows = []
for f in range(K):
    te = [ids[indep_idx[j]] for j in range(len(indep_idx)) if fold_of_sample[ids[indep_idx[j]]] == f]
    tr = train_ids_of_fold[f]
    by_d = {}
    for sid in te:
        d = digits[ids.index(sid)]
        by_d.setdefault(d, {"n_test": 0, "n_leaked": 0})
        by_d[d]["n_test"] += 1
        if any(sha[o] == sha[sid] for o in tr):
            by_d[d]["n_leaked"] += 1
            leak_rows.append({"fold": f, "sample": sid, "digit": d,
                              "plate": plates_all[ids.index(sid)],
                              "same_sha_in_train": [o for o in tr if sha[o] == sha[sid]]})
    leak[str(f)] = {
        "n_test": len(te),
        "n_leaked": sum(v["n_leaked"] for v in by_d.values()),
        "by_digit": {str(k): v for k, v in sorted(by_d.items())},
    }

print("\n每折测试集中，训练集存在完全相同位图的样本数：")
print("  %-6s %-8s %-10s %-10s %s" % ("fold", "测试数", "泄漏数", "占比", "按数字"))
tot_test = tot_leak = 0
for f in range(K):
    e = leak[str(f)]
    tot_test += e["n_test"]
    tot_leak += e["n_leaked"]
    d_str = " ".join("%s:%d/%d" % (d, v["n_leaked"], v["n_test"])
                     for d, v in e["by_digit"].items() if v["n_leaked"])
    print("  %-6d %-8d %-10d %-10s %s" % (f, e["n_test"], e["n_leaked"],
                                          "%.1f%%" % (100.0 * e["n_leaked"] / e["n_test"]), d_str or "-"))
print("  合计泄漏 %d / %d = %.1f%%" % (tot_leak, tot_test, 100.0 * tot_leak / tot_test))

by_digit_leak = {}
for r in leak_rows:
    e = by_digit_leak.setdefault(str(r["digit"]), {"n_leaked": 0, "folds": [], "samples": []})
    e["n_leaked"] += 1
    e["folds"].append(r["fold"])
    e["samples"].append(r["sample"])
print("\n按数字：")
for d, e in sorted(by_digit_leak.items(), key=lambda x: int(x[0])):
    print("  digit=%s  泄漏 %d 份  折 %s" % (d, e["n_leaked"], sorted(set(e["folds"]))))

# ---- 近似重复（跨板、非完全相同）单列，不与完全重复混谈 ----
norms = {it["meta"]["sample_id"]: T.normalize(it["mask"], "N1_h24_center") for it in items}
near = []
for i in range(len(items)):
    for j in range(i + 1, len(items)):
        a, b = items[i], items[j]
        sa, sb = a["meta"]["sample_id"], b["meta"]["sample_id"]
        if sha[sa] == sha[sb]:
            continue
        iou = T.iou(norms[sa], norms[sb])
        if iou >= 0.95 and plate_key(a) != plate_key(b):
            near.append({"a": sa, "b": sb, "digit": a["digit"], "iou": round(iou, 4),
                         "plates": [plate_key(a), plate_key(b)]})
near.sort(key=lambda x: -x["iou"])
near_iou1 = [x for x in near if x["iou"] >= 0.9999]
# 近似重复的泄漏（>=0.95 但非同像素）：只作参考，不与"完全相同"合并
near_leak = {}
for f in range(K):
    te = [ids[indep_idx[j]] for j in range(len(indep_idx)) if fold_of_sample[ids[indep_idx[j]]] == f]
    tr = train_ids_of_fold[f]
    n = 0
    for sid in te:
        if any(T.iou(norms[sid], norms[o]) >= 0.95 for o in tr):
            n += 1
    near_leak[str(f)] = {"n_test": len(te), "n_near_leaked": n}
print("\n【单列，勿与完全相同混谈】跨板近似重复对（IoU>=0.95 且非逐像素相同）：%d 对，其中 IoU≈1.0 的 %d 对"
      % (len(near), len(near_iou1)))
print("  近似重复（>=0.95）在训练折里能找到近似副本的测试样本："
      + "  ".join("fold%s %d/%d" % (f, near_leak[f]["n_near_leaked"], near_leak[f]["n_test"]) for f in near_leak))

# ---- 可行性：字形变体隔离方案 ----
print("\n" + "-" * 100)
print("字形变体隔离方案可行性")
print("-" * 100)

# V1：以完全相同位图为组，再做 GroupKFold
# 【M3-A.2.2 修正】V1 的输入范围限定为 S16_independent 的 93 份样本。
# 旧版直接用 items（94 份，含 derived 0），与"derived 不作为独立真实样本参与分类"
# 的来源纪律冲突，也让 V1 与 A 组的评估对象不一致。旧数字归档在
# m3a2_1_leak_v1_all94_superseded.json，完整修正版见 m3a2_2_variant_groupkfold.json。
indep_ids = [ids[i] for i in indep_idx]
indep_digits = {ids[i]: digits[i] for i in indep_idx}
by_sha_indep = {}
for sid in indep_ids:
    by_sha_indep.setdefault(sha[sid], []).append(sid)
uniq_groups = sorted(by_sha_indep.keys())
gid = {h: k for k, h in enumerate(uniq_groups)}
gvec = np.array([gid[sha[sid]] for sid in indep_ids])
gk1 = GroupKFold(n_splits=K)
v1 = {"scope": "S16_independent only (93)", "n_groups": len(uniq_groups),
      "max_group": max(len(v) for v in by_sha_indep.values()), "folds": {}}
v1_train_digits = {}
for f, (tr, te) in enumerate(gk1.split(np.arange(len(indep_ids)),
                                       np.array([indep_digits[s] for s in indep_ids]), gvec)):
    te_ids = [indep_ids[j] for j in te]
    by_d = {}
    for sid in te_ids:
        d = indep_digits[sid]
        by_d.setdefault(d, {"n_test": 0, "n_leaked": 0})
        by_d[d]["n_test"] += 1
    tr_sha = {sha[indep_ids[j]] for j in tr}
    for sid in te_ids:
        if sha[sid] in tr_sha:
            by_d[indep_digits[sid]]["n_leaked"] += 1
    v1_train_digits[str(f)] = {indep_digits[indep_ids[j]] for j in tr}
    v1["folds"][str(f)] = {"n_test": len(te_ids),
                           "n_leaked": sum(v["n_leaked"] for v in by_d.values()),
                           "by_digit": {str(k): v for k, v in sorted(by_d.items())}}
    print("  V1 fold%d 测试 %d 份  泄漏 %d  数字分布 %s"
          % (f, len(te_ids), v1["folds"][str(f)]["n_leaked"],
             " ".join("%d:%d" % (d, v["n_test"]) for d, v in sorted(by_d.items()))))

usable = {}
for d in range(10):
    usable[d] = sum(1 for f in range(K)
                    if v1["folds"][str(f)]["by_digit"].get(str(d), {}).get("n_test", 0) > 0
                    and d in v1_train_digits[str(f)])
v1["usable_folds"] = {str(k): v for k, v in usable.items()}
present = [d for d in range(10) if any(x == d for x in digits)]
usable_s = "  ".join("%d:%d/5" % (d, usable[d]) for d in present)
print("  V1 各数字可用折：" + usable_s)
print("  V1 结论：以完全相同位图为组后，同一副本不可能同时出现在训练与测试，泄漏按构造为 0。")

# V3：板级 + 字形，取"共享完全相同位图"的板连通分量 -> 是否会形成过大组
parent = {p: p for p in sorted({plate_key(it) for it in items})}


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra


for g in exact_groups:
    ps = [plate_key(x) for x in by_sha[g["sha256"]]]
    for p in ps[1:]:
        union(ps[0], p)

comp = {}
for p in parent:
    comp.setdefault(find(p), []).append(p)
comp_list = sorted(comp.values(), key=lambda c: -len(c))
print("\n  若把\"板级分组\"与\"字形完全相同\"同时作为约束，板会被合并成连通分量：%d 个（原 30 块板）"
      % len(comp_list))
for c in comp_list:
    if len(c) > 1:
        n_s = sum(1 for p in plates_all if p in c)
        ds = sorted({digits[i] for i, p in enumerate(plates_all) if p in c})
        print("    合并组 %s ：%d 块板 / %d 样本 / 数字 %s"
              % (",".join(sorted(c)), len(c), n_s, ",".join(map(str, ds))))
print("  最大合并组 %d 块板（明细见 JSON）" % max(len(c) for c in comp_list))

out = {
    "stage": "M3-A.2.1",
    "k": K,
    "n_samples": len(items),
    "exact_duplicate_groups": exact_groups,
    "cross_plate_groups": cross_plate,
    "leak_by_fold": leak,
    "leak_total": {"n_test": tot_test, "n_leaked": tot_leak},
    "leak_by_digit": by_digit_leak,
    "leak_samples": leak_rows,
    "near_duplicates_cross_plate": near,
    "near_duplicate_summary": {"n_pairs": len(near), "n_pairs_iou_near_1": len(near_iou1),
                               "near_leak_by_fold": near_leak},
    "variant_isolation": {
        "V1_exact_bitmap_groupkfold": v1,
        "V3_plate_components_by_shared_bitmap": {
            "n_components": len(comp_list),
            "components": comp_list,
            "max_component_plates": max(len(c) for c in comp_list),
        },
        "note": "V1 以完全相同位图为组，天然 0 泄漏；V3 说明若同时约束板与字形，板会被合并成连通分量",
    },
}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("\n输出: %s" % OUT)
