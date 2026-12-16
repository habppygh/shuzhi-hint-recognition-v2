"""M3-A.1：审核修正 —— 归一化拓扑检查、模板重复性审计、derived 0 来源坐标核对。

本脚本只做"检查并提供数据"，不改任何已通过验收的算法参数。
所有结论都输出数字，不靠肉眼。

三项：
  1. 拓扑检查：孔洞数 / 连通域数 / 侵蚀步数 / 缩放后墨量比，native vs 归一化。
     另做重采样稳定性对照（LINEAR+128 / NEAREST / AREA+128），证明 128 阈值是否够稳。
  2. 重复性审计：完全相同的二值图数量、IoU 聚类后的有效字形变体数、同一提示板内重复对。
  3. derived 0 核对：split 报告、坐标、裁剪像素、SHA256 与模板库文件逐项比对。
"""
import hashlib
import json
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import inkmask
import m3_common as C
import m3_templates as T

CLUSTER_THRESHOLDS = (0.95, 0.98, 0.99)


# ---------------- 基础 ----------------

def cc_count(mask_bool, conn=8):
    m = (mask_bool.astype(np.uint8)) * 255
    n, _ = cv2.connectedComponents(m, connectivity=conn)
    return int(n - 1)


def erode_steps(mask_bool, limit=20):
    """逐次 3x3 侵蚀直到为空，返回次数（≈ 笔画厚度一半）。"""
    m = (mask_bool.astype(np.uint8)) * 255
    k = np.ones((3, 3), np.uint8)
    n = 0
    while m.any() and n < limit:
        m = cv2.erode(m, k, iterations=1)
        n += 1
    return n


def holes_of(mask_bool):
    return int(inkmask.holes((mask_bool.astype(np.uint8)) * 255, 8))


def topo(mask_bool):
    return {
        "w": int(mask_bool.shape[1]), "h": int(mask_bool.shape[0]),
        "ink": int(mask_bool.sum()),
        "holes": holes_of(mask_bool),
        "cc": cc_count(mask_bool),
        "erode_steps": erode_steps(mask_bool),
    }


def digest(mask_bool):
    h = hashlib.sha256()
    h.update(str(mask_bool.shape).encode())
    h.update(np.ascontiguousarray(mask_bool.astype(np.uint8)).tobytes())
    return h.hexdigest()[:16]


# ---------------- 1. 拓扑检查 ----------------

def check_topology(items, scheme="N1_h24_center"):
    rows = []
    for it in items:
        nat = topo(it["mask"])
        nrm = T.normalize(it["mask"], scheme)
        nb = nrm > 0
        nrmt = topo(nb)
        # 缩放后墨量比：归一化墨量 / (原墨量 * s^2)，接近 1 说明笔画粗细没被重采样改掉
        s = T.TARGET / float(it["mask"].shape[0])
        expect = nat["ink"] * (s ** 2)
        ratio = (nrmt["ink"] / expect) if expect else None
        rows.append({
            "sample_id": it["meta"]["sample_id"],
            "digit": it["digit"],
            "provenance": it["meta"]["provenance"],
            "scale": round(s, 4),
            "native": nat, "norm": nrmt,
            "ink_ratio_vs_scaled": None if ratio is None else round(float(ratio), 3),
            "holes_kept": nat["holes"] == nrmt["holes"],
            "cc_kept": nat["cc"] == nrmt["cc"],
            "erode_kept": nat["erode_steps"] == nrmt["erode_steps"],
        })
    return rows


def stability(items, scheme="N1_h24_center"):
    """同一 N1 几何，换三种重采样，看孔洞/连通域是否一致（数据证明 128 阈值稳定性）。"""
    variants = [
        ("linear_128（当前）", dict(interp=cv2.INTER_LINEAR, thr=128)),
        ("nearest_无阈值", dict(interp=cv2.INTER_NEAREST, thr=None)),
        ("area_128", dict(interp=cv2.INTER_AREA, thr=128)),
    ]
    out = {}
    for label, kw in variants:
        hole_diff, cc_diff, sum_holes = 0, 0, 0
        for it in items:
            nat = topo(it["mask"])
            a = T.normalize(it["mask"], scheme, **kw)
            t = topo(a > 0)
            sum_holes += t["holes"]
            if t["holes"] != nat["holes"]:
                hole_diff += 1
            if t["cc"] != nat["cc"]:
                cc_diff += 1
        out[label] = {"n": len(items), "hole_mismatch": hole_diff,
                      "cc_mismatch": cc_diff, "total_holes": sum_holes}
    return out


def fig_topology(rows, out_path, zoom=6):
    """每个数字一行：native / normalized，并标 href / cc。缺失数字明确写 NO SAMPLE。"""
    sub = T.CANVAS * zoom
    label_w, pad, header = 150, 10, 40
    picks = {}
    for r in rows:
        picks.setdefault(r["digit"], []).append(r)
    maxn = max(len(v) for v in picks.values())
    per = min(maxn, 4)
    W = label_w + per * (sub * 2 + 10 + pad)
    H = header + 10 * (sub + 20)
    canvas = np.full((H, W, 3), 22, np.uint8)
    cv2.putText(canvas, "topology check (N1): left=native binary  right=normalized %dx%d" % (T.CANVAS, T.CANVAS),
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
    for d in range(10):
        y0 = header + d * (sub + 20)
        rs = picks.get(d, [])[:per]
        cv2.putText(canvas, "digit %d  n=%d" % (d, len(picks.get(d, []))), (8, y0 + sub // 2 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        if not rs:
            cv2.putText(canvas, "NO SAMPLE", (label_w, y0 + sub // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 230), 1, cv2.LINE_AA)
            continue
        for j, r in enumerate(rs):
            x0 = label_w + j * (sub * 2 + 10 + pad)
            # native
            nm = cv2.resize((r["native_mask"].astype(np.uint8)) * 255, None, fx=zoom, fy=zoom,
                            interpolation=cv2.INTER_NEAREST)
            nm = cv2.cvtColor(nm, cv2.COLOR_GRAY2BGR)
            canvas[y0:y0 + nm.shape[0], x0:x0 + nm.shape[1]] = nm
            # normalized（注意 norm_mask 已是 0/255，再乘 255 会 uint8 溢出变黑）
            zm = cv2.resize(((r["norm_mask"] > 0).astype(np.uint8)) * 255, None, fx=zoom, fy=zoom,
                            interpolation=cv2.INTER_NEAREST)
            zm = cv2.cvtColor(zm, cv2.COLOR_GRAY2BGR)
            x1 = x0 + nm.shape[1] + 10
            canvas[y0:y0 + zm.shape[0], x1:x1 + zm.shape[1]] = zm
            flag = "OK" if (r["holes_kept"] and r["cc_kept"]) else "CHANGED"
            col = (80, 200, 80) if flag == "OK" else (60, 60, 230)
            cv2.putText(canvas, "h%d/%d c%d/%d %s" % (r["native"]["holes"], r["norm"]["holes"],
                                                     r["native"]["cc"], r["norm"]["cc"], flag),
                        (x0, y0 + nm.shape[0] + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.33, col, 1, cv2.LINE_AA)
    cv2.imwrite(out_path, canvas)
    return out_path


def n1b_metrics(items):
    """N1 几何 + 最近邻重采样（不做二次阈值）作为诊断候选，不进选择逻辑。"""
    prov = {}
    for it in items:
        if it["meta"]["provenance"] == "S16_independent":
            prov[it["digit"]] = prov.get(it["digit"], 0) + 1
    main = [d for d in sorted({it["digit"] for it in items}) if prov.get(d, 0) >= 2]
    norm = {}
    for it in items:
        norm.setdefault(it["digit"], []).append(
            T.normalize(it["mask"], "N1_h24_center", interp=cv2.INTER_NEAREST, thr=None))
    w = {d: T._within(norm[d]) for d in main}
    w = {k: v for k, v in w.items() if v is not None}
    means = T._means(norm, main)
    b = T._min_between(means, main)
    mw = float(np.mean(list(w.values())))
    dist = []
    for it in items:
        h0, w0 = it["mask"].shape
        a = T.normalize(it["mask"], "N1_h24_center", interp=cv2.INTER_NEAREST, thr=None)
        ys, xs = np.where(a > 0)
        if len(xs) == 0:
            continue
        w1, h1 = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        dist.append(abs(np.log2((w1 / float(h1)) / (w0 / float(h0)))))
    return {
        "desc": "N1 几何（高24等比+外接框居中）+ INTER_NEAREST 重采样，不做二次阈值",
        "main_digits": main,
        "within_by_digit": {str(k): round(v, 4) for k, v in w.items()},
        "mean_within": round(mw, 4),
        "min_between": None if b is None else round(b, 4),
        "ratio_between_over_within": None if b is None else round(b / mw, 3),
        "aspect_distortion": round(float(np.mean(dist)), 4) if dist else None,
        "note": "仅诊断，不参与方案选择；是否在 M3-B 采用需人工决定",
    }


def fig_hole_loss(items, out_path, zoom=14):
    """孔洞丢失证据图：native / linear+128 / nearest，逐样本并排。"""
    bad = []
    for it in items:
        h0 = holes_of(it["mask"])
        a = T.normalize(it["mask"], "N1_h24_center")
        if holes_of(a > 0) != h0:
            bad.append(it)
    if not bad:
        return None
    rows = len(bad)
    cw, ch = T.CANVAS * zoom, T.CANVAS * zoom
    W = 150 + 3 * (cw + 14)
    H = 44 + rows * (ch + 26)
    canvas = np.full((H, W, 3), 22, np.uint8)
    cv2.putText(canvas, "hole lost after normalization  (native vs linear+128 vs nearest)",
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
    heads = ["native", "linear+128 (N1)", "nearest (N1b)"]
    for j, hh in enumerate(heads):
        cv2.putText(canvas, hh, (150 + j * (cw + 14), 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (170, 200, 255), 1, cv2.LINE_AA)
    for i, it in enumerate(bad):
        y0 = 50 + i * (ch + 26)
        cv2.putText(canvas, it["meta"]["sample_id"][-12:], (8, y0 + ch // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
        variants = [
            (it["mask"], "h=%d" % holes_of(it["mask"]), (80, 200, 80)),
            (T.normalize(it["mask"], "N1_h24_center") > 0,
             "h=%d LOST" % holes_of(T.normalize(it["mask"], "N1_h24_center") > 0), (60, 60, 230)),
            (T.normalize(it["mask"], "N1_h24_center", interp=cv2.INTER_NEAREST, thr=None) > 0,
             "h=%d" % holes_of(T.normalize(it["mask"], "N1_h24_center",
                                           interp=cv2.INTER_NEAREST, thr=None) > 0), (80, 200, 80)),
        ]
        for j, (m, lab, col) in enumerate(variants):
            b = cv2.resize((m.astype(np.uint8)) * 255, None, fx=zoom, fy=zoom,
                           interpolation=cv2.INTER_NEAREST)
            b = cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)
            x0 = 150 + j * (cw + 14)
            hh, ww = b.shape[:2]
            canvas[y0:y0 + hh, x0:x0 + ww] = b
            cv2.putText(canvas, lab, (x0, y0 + hh + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.33, col, 1, cv2.LINE_AA)
    cv2.imwrite(out_path, canvas)
    return out_path


# ---------------- 2. 重复性审计 ----------------

def _cluster_iou(masks, thr):
    """并查集：IoU >= thr 归为同一变体。"""
    n = len(masks)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if T.iou(masks[i], masks[j]) >= thr:
                union(i, j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def audit_duplicates(items, scheme="N1_h24_center"):
    """不删任何样本，只统计重复度；重复度决定交叉验证必须按板分组。"""
    per_digit = {}
    all_exact_groups = []
    for d in range(10):
        its = [it for it in items if it["digit"] == d]
        if not its:
            per_digit[str(d)] = {"n": 0, "note": "no sample"}
            continue
        norms = [T.normalize(it["mask"], scheme) for it in its]
        # 完全相同（按 native 尺寸+内容）
        by_digest = {}
        for it in its:
            by_digest.setdefault(digest(it["mask"]), []).append(it["meta"]["sample_id"])
        exact_groups = [v for v in by_digest.values() if len(v) >= 2]
        exact_dup_extra = sum(len(v) - 1 for v in exact_groups)
        all_exact_groups += [{"digit": d, "samples": v} for v in exact_groups]
        # IoU 聚类（归一化后比较，几何一致）
        clus = {thr: _cluster_iou(norms, thr) for thr in CLUSTER_THRESHOLDS}
        # 同一提示板内相同数字
        by_plate = {}
        for it in its:
            key = (it["meta"]["plate_kind"], it["meta"]["plate_index"])
            by_plate.setdefault(key, []).append(it["meta"]["sample_id"])
        plate_dups = {("%s%02d" % ("R" if k[0] == "row" else "C", k[1])): v
                      for k, v in by_plate.items() if len(v) >= 2}
        per_digit[str(d)] = {
            "n": len(its),
            "unique_exact": len(by_digest),
            "exact_duplicate_extra": exact_dup_extra,
            "exact_duplicate_groups": exact_groups,
            "variants_at": {str(thr): len(clus[thr]) for thr in CLUSTER_THRESHOLDS},
            "within_plate_dup": {k: v for k, v in plate_dups.items()},
            "within_plate_dup_pairs": int(sum(len(v) * (len(v) - 1) // 2 for v in plate_dups.values())),
        }
    total_exact_groups = len(all_exact_groups)
    return per_digit, all_exact_groups, total_exact_groups


# ---------------- 3. derived 0 来源核对 ----------------

def check_derived0(items, lib_root=None):
    lib_root = lib_root or C.TPL_DIR
    d0 = [it for it in items if it["meta"]["provenance"] == "derived_from_glued_block"]
    if not d0:
        return {"found": False, "note": "本次没有 derived 0（可能被闸门拒绝）"}
    it = d0[0]
    m = it["meta"]
    rep_path = os.path.join(C.DEBUG_DIR, "split_10_report.json")
    rep = json.load(open(rep_path, encoding="utf-8"))
    img = C.load(C.S_TEMPLATE)[0]
    b = m["bbox_in_image"]
    crop = img[b["y"]:b["y"] + b["h"], b["x"]:b["x"] + b["w"]]
    sid = m["sample_id"]
    ddir = os.path.join(lib_root, "0")
    src_file = os.path.join(ddir, sid + "_src.png")
    bin_file = os.path.join(ddir, sid + "_bin.png")
    norm_file = os.path.join(ddir, sid + "_norm.png")
    lib_src = cv2.imread(src_file) if os.path.exists(src_file) else None

    # 1) 报告与当前块一致
    blk = rep.get("block", {})
    gate = {
        "status_ok": rep.get("status") == "OK",
        "accepted": bool((rep.get("verification") or {}).get("accepted")),
        "block_id_match": blk.get("id") == m.get("sample_id", "").replace("_SPLIT0", "_0")
        or blk.get("id", "").startswith(m["sample_id"].split("_")[0]),
        "source_sha256_match": blk.get("source_sha256") == m["source_sha256"],
        "cut_match": rep.get("final_cut") == m["split_cut"],
    }
    # 2) 坐标必须能从原图裁出与库中 _src.png 完全相同的像素
    crop_ok = None
    if lib_src is not None:
        crop_ok = bool(crop.shape[:2] == lib_src.shape[:2] and np.array_equal(crop, lib_src))
    # 3) 二值图必须等于 clean_mask 在该坐标处的裁剪
    bin_ok = None
    if os.path.exists(bin_file):
        lib_bin = cv2.imread(bin_file, cv2.IMREAD_GRAYSCALE)
        bin_ok = bool(lib_bin is not None and lib_bin.shape == it["mask"].shape
                      and np.array_equal((lib_bin > 0), it["mask"]))
    # 4) 归一化图必须等于按声明方案重算的结果
    norm_ok = None
    if os.path.exists(norm_file):
        lib_norm = cv2.imread(norm_file, cv2.IMREAD_GRAYSCALE)
        rec = T.normalize(it["mask"], m.get("normalize_scheme") or "N1_h24_center")
        norm_ok = bool(lib_norm is not None and lib_norm.shape == rec.shape
                       and np.array_equal((lib_norm > 0), (rec > 0)))
    return {
        "found": True, "sample_id": sid,
        "gate": gate, "gate_all_ok": all(gate.values()),
        "split_origin_in_block": m.get("split_origin_in_block"),
        "bbox_in_image": b,
        "bbox_w_equals_mask": b["w"] == it["mask"].shape[1],
        "bbox_h_equals_mask": b["h"] == it["mask"].shape[0],
        "src_pixels_match_bbox_crop": crop_ok,
        "bin_matches_clean_mask": bin_ok,
        "norm_matches_recompute": norm_ok,
        "source_sha256": m["source_sha256"],
        "split_report_sha256": m.get("split_report_sha256"),
        "files_exist": {"src": os.path.exists(src_file), "bin": os.path.exists(bin_file),
                        "norm": os.path.exists(norm_file), "json": os.path.exists(os.path.join(ddir, sid + ".json"))},
    }


# ---------------- main ----------------

if __name__ == "__main__":
    items = T.build_samples()
    for it in items:
        it["_m"] = it["mask"]
    scheme = "N1_h24_center"

    rows = check_topology(items, scheme)
    for r, it in zip(rows, items):
        r["native_mask"] = it["mask"]
        r["norm_mask"] = T.normalize(it["mask"], scheme)
    stab = stability(items, scheme)
    n1b = n1b_metrics(items)
    dup, exact_groups, n_exact_groups = audit_duplicates(items, scheme)
    d0 = check_derived0(items)

    os.makedirs(C.DEBUG_DIR, exist_ok=True)
    p = fig_topology(rows, os.path.join(C.DEBUG_DIR, "m3a1_topology.png"))
    ph = fig_hole_loss(items, os.path.join(C.DEBUG_DIR, "m3a1_hole_loss.png"))

    report = {
        "scheme": scheme,
        "n_items": len(items),
        "topology_row_count": len(rows),
        "topology_summary": {
            "holes_kept": sum(1 for r in rows if r["holes_kept"]),
            "cc_kept": sum(1 for r in rows if r["cc_kept"]),
            "erode_kept": sum(1 for r in rows if r["erode_kept"]),
        },
        "topology_by_digit": {},
        "stability": stab,
        "n1b_diagnostic": n1b,
        "duplicates": dup,
        "exact_duplicate_groups": exact_groups,
        "derived0": d0,
    }
    # 按数字汇总拓扑（每个数字只报首样本细节，避免 43 个 1 淹掉表格）
    for d in range(10):
        rs = [r for r in rows if r["digit"] == d]
        if not rs:
            report["topology_by_digit"][str(d)] = {"n": 0, "note": "no sample"}
            continue
        report["topology_by_digit"][str(d)] = {
            "n": len(rs),
            "holes_native": sorted({r["native"]["holes"] for r in rs}),
            "holes_norm": sorted({r["norm"]["holes"] for r in rs}),
            "cc_native": sorted({r["native"]["cc"] for r in rs}),
            "cc_norm": sorted({r["norm"]["cc"] for r in rs}),
            "erode_steps_native": sorted({r["native"]["erode_steps"] for r in rs}),
            "erode_steps_norm": sorted({r["norm"]["erode_steps"] for r in rs}),
            "all_holes_kept": all(r["holes_kept"] for r in rs),
            "all_cc_kept": all(r["cc_kept"] for r in rs),
            "ink_ratio_range": [min(r["ink_ratio_vs_scaled"] for r in rs),
                                max(r["ink_ratio_vs_scaled"] for r in rs)],
        }
    with open(os.path.join(C.DEBUG_DIR, "m3a1_audit.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # ---- 打印 ----
    print("=" * 90)
    print("M3-A.1 审核检查   样本 %d   归一化 %s" % (len(items), scheme))
    print("=" * 90)
    print("\n[1] 拓扑：孔洞/连通域/侵蚀步数 原图 vs 归一化")
    print(f"{'数字':<5}{'n':<5}{'孔洞 native→norm':<22}{'连通域 native→norm':<24}{'侵蚀步数':<14}{'孔洞全保留'}")
    for d in range(10):
        e = report["topology_by_digit"][str(d)]
        if e.get("n", 0) == 0:
            print(f"{d:<5}{0:<5}{'NO SAMPLE'}")
            continue
        print(f"{d:<5}{e['n']:<5}{str(e['holes_native'])+' -> '+str(e['holes_norm']):<22}"
              f"{str(e['cc_native'])+' -> '+str(e['cc_norm']):<24}"
              f"{str(e['erode_steps_native'])+' -> '+str(e['erode_steps_norm']):<14}{e['all_holes_kept']}")
    print("  合计: 孔洞保留 %d/%d  连通域保留 %d/%d  侵蚀步数保留 %d/%d"
          % (report["topology_summary"]["holes_kept"], len(rows),
             report["topology_summary"]["cc_kept"], len(rows),
             report["topology_summary"]["erode_kept"], len(rows)))

    print("\n[2] 重采样稳定性（同一 N1 几何，换插值/阈值）")
    for k, v in stab.items():
        print(f"  {k:<20} 孔洞不一致 {v['hole_mismatch']}/{v['n']}   连通域不一致 {v['cc_mismatch']}/{v['n']}   孔洞总数 {v['total_holes']}")

    print("\n[2b] N1b 诊断候选（最近邻，不参与选择）")
    print(f"  mean_within={n1b['mean_within']}  min_between={n1b['min_between']}  "
          f"ratio={n1b['ratio_between_over_within']}  distortion={n1b['aspect_distortion']}")

    print("\n[3] 模板重复性（不删除任何样本）")
    print(f"{'数字':<5}{'n':<5}{'去重后':<8}{'完全相同组':<11}{'IoU0.95变体':<12}{'IoU0.98变体':<12}{'IoU0.99变体':<12}{'同板重复对'}")
    for d in range(10):
        e = dup[str(d)]
        if e.get("n", 0) == 0:
            print(f"{d:<5}{0:<5}{'NO SAMPLE'}")
            continue
        v = e["variants_at"]
        print(f"{d:<5}{e['n']:<5}{e['unique_exact']:<8}{len(e['exact_duplicate_groups']):<11}"
              f"{v['0.95']:<12}{v['0.98']:<12}{v['0.99']:<12}{e['within_plate_dup_pairs']}")

    print("\n[4] derived 0 核对")
    if not d0.get("found"):
        print("  未找到:", d0.get("note"))
    else:
        print(f"  sample_id={d0['sample_id']}  bbox={d0['bbox_in_image']}")
        print(f"  闸门全过={d0['gate_all_ok']}  {d0['gate']}")
        print(f"  bbox=掩膜尺寸: {d0['bbox_w_equals_mask'] and d0['bbox_h_equals_mask']}")
        print(f"  _src.png == 原图按 bbox 裁出: {d0['src_pixels_match_bbox_crop']}")
        print(f"  _bin.png == clean_mask 裁剪: {d0['bin_matches_clean_mask']}")
        print(f"  _norm.png == 按方案重算: {d0['norm_matches_recompute']}")
    print("\n输出: debug/m3/m3a1_audit.json, debug/m3/m3a1_topology.png"
          + (", debug/m3/m3a1_hole_loss.png" if ph else "（无孔洞丢失，未生成对照图）"))
