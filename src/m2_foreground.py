"""
M2：数字前景提取与笔画掩膜稳定性验证

只做一件事——把数字从金色底板里完整、干净地抠出来，并把底板边缘的假笔画去掉。
不识别数字、不做模板匹配、不做分组、不动 advance 阈值。

用法：
    python src/m2_foreground.py metrics          # 4 种阈值的量化对比（打印 + JSON）
    python src/m2_foreground.py all              # 生成 debug/m2/<stem>/ 全部调试图
    python src/m2_foreground.py all --stem S16   # 只做一张

产出：
    debug/m2/<stem>/original.png         原图（含 30 块板框）
    debug/m2/<stem>/roi.png              实际参与掩膜的 ROI（内缩 2px 后的范围）
    debug/m2/<stem>/binary_t15|20|25|30.png   每种阈值：原图/二值 上下对照，30 块板全在
    debug/m2/<stem>/selected_mask.png    选定阈值 + 残渣清理后的最终掩膜
    debug/m2/<stem>/edge_residue.png     板边缘残渣专项（含全局环形检查 + 放大证据）
    debug/m2/<stem>/final_char_bands.png 清理后重新切字的字块边界 + advance
    debug/m2/<stem>/plates/              30 块板的单独大图（原始/二值/最终掩膜三联）
    debug/m2/<stem>/metrics.json         本图的全部量化指标
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

import inkmask
from char_bands import runs
from layout import imread_unicode

ROOT = r"D:\shuzhi"
VIZ = os.path.join(ROOT, "out", "visualizations")
DBG = os.path.join(ROOT, "debug", "m2")
THRESHOLDS = (15, 20, 25, 30)
SELECTED = inkmask.INK_THRESHOLD

STEMS = [
    ("S16", "MuMu-20261211-035706-099"),
    ("S17", "MuMu-20261211-230729-516"),
    ("S18", "MuMu-20261211-231556-517"),
    ("S07", "MuMu-20261205-151436-982"),
    ("S54", "MuMu-20261204-012608-784"),
]

MINOR_AREA = 40          # <40px 视为"小碎块"候选（真实单字最小约 120px：1 = 11×20）
RING_FRAC = 0.85         # ROI 最外圈单行/单列墨水占比超过它 = 贴边渗色
HOLE_MIN_AREA = 8        # 面积 ≥8px 的孔洞才算"真孔洞"（0/4/6/8/9 的结构孔），1~2px 是抗锯齿针眼


# ---------------------------------------------------------------- 量化指标
def plate_metrics(roi: np.ndarray, axis: str = "x") -> dict:
    """单个 ROI 在"不清理残渣"的原始掩膜上的结构指标。"""
    m = inkmask.raw_mask(roi, SELECTED)
    return _metrics_from_mask(roi, m, axis)


def _metrics_from_mask(roi: np.ndarray, m: np.ndarray, axis: str = "x") -> dict:
    cs = inkmask.comps(m)
    stripes = inkmask.edge_stripes(m)
    stripe_labels = {c["label"] for c in stripes}
    minor = [c for c in cs if c["area"] < MINOR_AREA and c["label"] not in stripe_labels]
    prof = m.any(axis=0) if axis == "x" else m.any(axis=1)
    bands = runs(prof)
    h, w = m.shape
    ring = max(m[0].mean(), m[-1].mean(), m[:, 0].mean(), m[:, -1].mean())
    return {
        "ink": int(m.sum()),
        "n_comp": len(cs),
        "n_minor": len(minor),
        "minor": [{"w": c["w"], "h": c["h"], "area": c["area"]} for c in minor],
        "n_stripe": len(stripes),
        "stripe_px": int(sum(c["area"] for c in stripes)),
        "holes": inkmask.holes(m),
        "holes_real": inkmask.holes(m, HOLE_MIN_AREA),
        "n_band": len(bands),
        "band_w": [e - s + 1 for s, e in bands],
        "ring_frac": round(float(ring), 3),
        "bleed": bool(ring >= RING_FRAC),
    }


def stem_metrics(stem: str, thresholds=THRESHOLDS) -> dict:
    d = os.path.join(VIZ, stem)
    meta = json.load(open(os.path.join(d, "roi.json"), encoding="utf-8"))
    img = imread_unicode(meta["source"])
    out = {"stem": stem, "source": meta["source"], "thresholds": {}, "plates": []}

    for t in thresholds:
        agg = {"ink": 0, "yellow": 0, "dark": 0, "transition": 0, "n_comp": 0, "n_minor": 0,
               "minor_h": {}, "n_stripe": 0, "stripe_px": 0, "holes": 0, "holes_real": 0,
               "bands_row": 0, "bands_col": 0, "max_band_w": 0, "bleed": 0, "plates": 60,
               "ink_bgr": np.zeros(3)}
        for kind, key, axis in (("R", "row_plates", "x"), ("C", "col_plates", "y")):
            for i, p in enumerate(meta[key]):
                roi, _, _ = inkmask.plate_roi(img, p)
                m = inkmask.raw_mask(roi, t)
                mt = _metrics_from_mask(roi, m, axis)
                cc = inkmask.color_classes(roi, m)
                for k in ("ink", "yellow", "dark", "transition"):
                    agg[k] += cc[k]
                sel = m.astype(bool)
                if sel.any():
                    agg["ink_bgr"] += roi[sel].sum(axis=0)
                agg["n_comp"] += mt["n_comp"]
                agg["n_minor"] += mt["n_minor"]
                for c in mt["minor"]:
                    agg["minor_h"][c["h"]] = agg["minor_h"].get(c["h"], 0) + 1
                agg["n_stripe"] += mt["n_stripe"]
                agg["stripe_px"] += mt["stripe_px"]
                agg["holes"] += mt["holes"]
                agg["holes_real"] += mt["holes_real"]
                agg["bands_row" if kind == "R" else "bands_col"] += mt["n_band"]
                agg["max_band_w"] = max(agg["max_band_w"], max(mt["band_w"], default=0))
                agg["bleed"] += 1 if mt["bleed"] else 0
                if t == SELECTED:
                    out["plates"].append({"kind": kind, "i": i, "plate": p, **mt})
        agg["minor_h"] = {str(k): v for k, v in sorted(agg["minor_h"].items())}
        agg["ink_bgr"] = [round(float(v / max(1, agg["ink"])), 1) for v in agg["ink_bgr"]]
        out["thresholds"][str(t)] = agg
    return out


def print_table(results: list[dict], thresholds=THRESHOLDS) -> None:
    for r in results:
        print(f"\n### {r['stem']}   ink均值BGR={r['thresholds'][str(thresholds[0])]['ink_bgr']}")
        print("   t   墨水量  黄/描边/过渡%      连通域 小碎块(高)  细条  孔洞(全部/真)  切块行/列 最宽 贴边")
        for t in thresholds:
            a = r["thresholds"][str(t)]
            pct = lambda v: 100.0 * v / max(1, a["ink"])
            minor_h = ",".join(f"h{k}×{v}" for k, v in a["minor_h"].items()) or "-"
            print(f"   {t:<3d} {a['ink']:6d}  {pct(a['yellow']):4.1f}/{pct(a['dark']):4.1f}/{pct(a['transition']):4.1f}"
                  f"   {a['n_comp']:5d}  {a['n_minor']:2d}({minor_h:<10s}) {a['n_stripe']:3d}"
                  f"   {a['holes']:4d}/{a['holes_real']:<4d}   {a['bands_row']:3d}/{a['bands_col']:<3d}   {a['max_band_w']:2d}  {a['bleed']:2d}")


# ---------------------------------------------------------------- 绘图小工具
BG = (28, 28, 28)
LABEL = (0, 255, 255)


def put(img, text, org, scale=0.5, color=LABEL):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def mask_bgr(m: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(m * 255, cv2.COLOR_GRAY2BGR)


def cell_pair(crop: np.ndarray, mask: np.ndarray, scale: int, label: str,
              color_box=None) -> np.ndarray:
    """原始（上） + 二值（下），上下对照，带标签。"""
    up = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    dn = cv2.resize(mask_bgr(mask), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    if color_box is not None:
        cv2.rectangle(dn, (0, 0), (dn.shape[1] - 1, dn.shape[0] - 1), color_box, 1)
    w = max(up.shape[1], dn.shape[1])
    cv2.putText(up, label, (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, LABEL, 1, cv2.LINE_AA)
    canvas = np.full((up.shape[0] + dn.shape[0] + 8, w, 3), BG, np.uint8)
    canvas[0:up.shape[0], 0:up.shape[1]] = up
    canvas[up.shape[0] + 8:, 0:dn.shape[1]] = dn
    return canvas


def stack_cells(cells: list[np.ndarray], ncol: int, gap: int = 8) -> np.ndarray:
    """按列对齐的网格拼接（同一列里不同板宽会差 1~2px，必须按列取最大宽再放）。"""
    rows = [cells[i:i + ncol] for i in range(0, len(cells), ncol)]
    ncol_real = max(len(r) for r in rows)
    col_w = [max((r[j].shape[1] for r in rows if j < len(r)), default=0) for j in range(ncol_real)]
    row_h = [max(c.shape[0] for c in r) for r in rows]
    W = sum(col_w) + gap * (ncol_real + 1)
    H = sum(row_h) + gap * (len(rows) + 1)
    out = np.full((H, W, 3), BG, np.uint8)
    y = gap
    for r, h in zip(rows, row_h):
        x = gap
        for j, c in enumerate(r):
            out[y:y + c.shape[0], x:x + c.shape[1]] = c
            x += col_w[j] + gap
        y += h + gap
    return out


def section(title: str, canvas: np.ndarray) -> np.ndarray:
    bar = np.full((26, canvas.shape[1], 3), BG, np.uint8)
    put(bar, title, (8, 18), 0.55, (255, 255, 255))
    return np.vstack([bar, canvas])


def build_grid(img, meta, render) -> np.ndarray:
    """30 块板：行板区与列板区左右并排（两块区域宽高差别大，竖向堆会浪费面积）。"""
    rows = [render("R", i, p, inkmask.plate_roi(img, p)[0]) for i, p in enumerate(meta["row_plates"])]
    cols = [render("C", i, p, inkmask.plate_roi(img, p)[0]) for i, p in enumerate(meta["col_plates"])]
    return stack_sections(section("ROW hints R00-R14 (left block)", stack_cells(rows, 5)),
                          section("COL hints C00-C14 (top block)", stack_cells(cols, 8)))


def stack_sections(a: np.ndarray, b: np.ndarray, gap: int = 12) -> np.ndarray:
    """上下堆叠两块区域（宽度不同就右侧补底色）。"""
    w = max(a.shape[1], b.shape[1])
    pa = cv2.copyMakeBorder(a, 0, 0, 0, w - a.shape[1], cv2.BORDER_CONSTANT, value=BG)
    pb = cv2.copyMakeBorder(b, 0, 0, 0, w - b.shape[1], cv2.BORDER_CONSTANT, value=BG)
    return np.vstack([pa, np.full((gap, w, 3), BG, np.uint8), pb])


def join_sections(a: np.ndarray, b: np.ndarray, gap: int = 12) -> np.ndarray:
    h = max(a.shape[0], b.shape[0])
    pa = cv2.copyMakeBorder(a, 0, h - a.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=BG)
    pb = cv2.copyMakeBorder(b, 0, h - b.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=BG)
    return np.hstack([pa, np.full((h, gap, 3), BG, np.uint8), pb])


# ---------------------------------------------------------------- 各类调试图
def fig_original(img, meta, stem_dir):
    vis = img.copy()
    for tag, key in (("R", "row_plates"), ("C", "col_plates")):
        for i, p in enumerate(meta[key]):
            cv2.rectangle(vis, (p["x"], p["y"]), (p["x"] + p["w"] - 1, p["y"] + p["h"] - 1), (0, 255, 0), 1)
            put(vis, f"{tag}{i:02d}", (p["x"] + 2, p["y"] + 10), 0.3, (0, 0, 255))
    cv2.imwrite(os.path.join(stem_dir, "original.png"), vis)


def fig_roi(img, meta, stem_dir):
    """把真正喂给掩膜的像素范围标出来（内缩 INSET），并画出被排除的 2px 边框。"""
    vis = img.copy()
    for key in ("row_plates", "col_plates"):
        for p in meta[key]:
            cv2.rectangle(vis, (p["x"], p["y"]), (p["x"] + p["w"] - 1, p["y"] + p["h"] - 1), (0, 200, 255), 1)
            cv2.rectangle(vis, (p["x"] + inkmask.INSET, p["y"] + inkmask.INSET),
                          (p["x"] + p["w"] - inkmask.INSET - 1, p["y"] + p["h"] - inkmask.INSET - 1),
                          (255, 0, 255), 1)
    put(vis, f"orange=plate bbox  magenta=ROI used for mask (inset {inkmask.INSET}px)", (8, 20), 0.45, (255, 255, 255))
    cv2.imwrite(os.path.join(stem_dir, "roi.png"), vis)


def fig_threshold(img, meta, stem_dir, t):
    def render(kind, i, p, roi):
        return cell_pair(roi, inkmask.raw_mask(roi, t), 2, f"{kind}{i:02d}")
    canvas = build_grid(img, meta, render)
    head = np.full((24, canvas.shape[1], 3), BG, np.uint8)
    put(head, f"threshold: max|BGR - plate(90,174,206)| > {t}    [top = source, bottom = binary]", (8, 17), 0.5, (0, 255, 0))
    cv2.imwrite(os.path.join(stem_dir, f"binary_t{t}.png"), np.vstack([head, canvas]))


def fig_selected(img, meta, stem_dir):
    info_all = {}

    def render(kind, i, p, roi):
        m, info = inkmask.clean_mask(roi)
        info_all[f"{kind}{i:02d}"] = {"residue": info["residue"], "removed_px": info["removed_px"]}
        return cell_pair(roi, m, 2, f"{kind}{i:02d}", color_box=(0, 255, 0))

    canvas = build_grid(img, meta, render)
    head = np.full((24, canvas.shape[1], 3), BG, np.uint8)
    put(head, f"SELECTED mask: t={SELECTED} + edge-residue removal    [top = source, bottom = final mask]", (8, 17), 0.5, (0, 255, 0))
    cv2.imwrite(os.path.join(stem_dir, "selected_mask.png"), np.vstack([head, canvas]))
    return info_all


def fig_edge(img, meta, stem_dir, info_all):
    """板边缘残渣专项：① 30 块板贴边细条统计 ② 有残渣的板放大图（原始 + 二值并排）"""
    stat = []
    cells = []
    for key, kind in (("row_plates", "R"), ("col_plates", "C")):
        for i, p in enumerate(meta[key]):
            roi, _, _ = inkmask.plate_roi(img, p)
            m = inkmask.raw_mask(roi, SELECTED)
            stripes = inkmask.edge_stripes(m) + inkmask.edge_debris(m)
            stat.append({"plate": f"{kind}{i:02d}", "n": len(stripes),
                         "px": int(sum(s["area"] for s in stripes))})
            if not stripes:
                continue
            s = max(stripes, key=lambda c: c["area"])
            y0 = max(0, s["y"] - 8)
            y1 = min(roi.shape[0], s["y"] + s["h"] + 8)
            x0 = max(0, s["x"] - 4)
            x1 = min(roi.shape[1], s["x"] + s["w"] + 4)
            crop = cv2.resize(roi[y0:y1, x0:x1], None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
            mm = cv2.resize(mask_bgr(m[y0:y1, x0:x1]), None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(mm, ((s["x"] - x0) * 6 - 2, (s["y"] - y0) * 6 - 2),
                          ((s["x"] - x0 + s["w"]) * 6 + 2, (s["y"] - y0 + s["h"]) * 6 + 2), (0, 0, 255), 2)
            cv2.putText(mm, f"{s['w']}x{s['h']} {s['area']}px", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            h = min(crop.shape[0], mm.shape[0])
            cells.append(np.hstack([crop[:h], mm[:h]]))

    total = sum(s["n"] for s in stat)
    head = np.full((72, 900, 3), BG, np.uint8)
    put(head, "EDGE RESIDUE  |  stripe: span >= 50% of plate side AND thin side <= 3px   |   debris: touches border AND area < 40px", (8, 18), 0.5, (255, 255, 255))
    put(head, f"t={SELECTED}  plates with stripe: {sum(1 for s in stat if s['n'])}/30   total stripes: {total}", (8, 40), 0.5, (0, 255, 0) if total else (0, 200, 0))
    hit = ", ".join(f"{s['plate']}×{s['n']}" for s in stat if s["n"]) or "none"
    put(head, f"hit: {hit}", (8, 62), 0.45, (0, 0, 255) if total else (200, 200, 200))
    body = stack_cells(cells, 2) if cells else np.full((160, 900, 3), BG, np.uint8)
    if not cells:
        put(body, "no residue found on this screenshot -> nothing to enlarge", (8, 40), 0.55, (200, 200, 200))
    body = cv2.copyMakeBorder(body, 0, 0, 0, max(0, head.shape[1] - body.shape[1]), cv2.BORDER_CONSTANT, value=BG)
    cv2.imwrite(os.path.join(stem_dir, "edge_residue.png"), np.vstack([head, body]))
    return total


def fig_bands(img, meta, stem_dir):
    """清理后重新切字，画字块边界与 advance（与 char_bands 口径一致，便于比对）。"""
    out = {}
    for kind, key, axis, scale in (("R", "row_plates", "x", 2), ("C", "col_plates", "y", 2)):
        cells = []
        for i, p in enumerate(meta[key]):
            roi, ox, oy = inkmask.plate_roi(img, p)
            m, _ = inkmask.clean_mask(roi)
            prof = m.any(axis=0) if axis == "x" else m.any(axis=1)
            bands = runs(prof)
            out[f"{kind}{i:02d}"] = [{"a0": int((ox if axis == 'x' else oy) + s),
                                     "a1": int((ox if axis == 'x' else oy) + e),
                                     "w": int(e - s + 1)} for s, e in bands]
            up = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            canvas = np.full((up.shape[0] + 14, up.shape[1] + 30, 3), BG, np.uint8)
            canvas[14:, 30:] = up
            put(canvas, f"{kind}{i:02d}", (1, 11), 0.32)
            for s, e in bands:
                if axis == "x":
                    cv2.rectangle(canvas, (30 + s * scale, 14), (30 + (e + 1) * scale, canvas.shape[0] - 1), (0, 255, 0), 1)
                else:
                    cv2.rectangle(canvas, (30, 14 + s * scale), (canvas.shape[1] - 1, 14 + (e + 1) * scale), (0, 255, 0), 1)
            for a, b in zip(bands, bands[1:]):
                adv = b[0] - a[0]
                if axis == "x":
                    cv2.putText(canvas, str(adv), (30 + a[0] * scale + 2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 0), 1)
                else:
                    cv2.putText(canvas, str(adv), (1, 14 + a[0] * scale + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 0), 1)
            cells.append(canvas)
        grid = stack_cells(cells, 5)
        fig = section(("ROW" if kind == "R" else "COL") + " char bands (green=band, yellow=advance px)", grid)
        if kind == "R":
            rows_fig = fig
        else:
            cols_fig = fig
    cv2.imwrite(os.path.join(stem_dir, "final_char_bands.png"), stack_sections(rows_fig, cols_fig))
    return out


def fig_plates(img, meta, stem_dir):
    """每块板单独一张三联图：原始 / 二值(t20) / 最终掩膜。"""
    d = os.path.join(stem_dir, "plates")
    os.makedirs(d, exist_ok=True)
    for key, kind in (("row_plates", "R"), ("col_plates", "C")):
        for i, p in enumerate(meta[key]):
            roi, _, _ = inkmask.plate_roi(img, p)
            m20 = inkmask.raw_mask(roi, SELECTED)
            mf, info = inkmask.clean_mask(roi)
            s = 5
            up = cv2.resize(roi, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
            a = cv2.resize(mask_bgr(m20), None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
            b = cv2.resize(mask_bgr(mf), None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
            gap = np.full((up.shape[0], 8, 3), BG, np.uint8)
            out = np.hstack([up, gap, a, gap, b])
            head = np.full((22, out.shape[1], 3), BG, np.uint8)
            put(head, f"{kind}{i:02d}  ink={int(mf.sum())}  stripes_removed={len(info['residue'])}"
                      f"  plate=({p['x']},{p['y']},{p['w']},{p['h']})", (4, 15), 0.45, (255, 255, 255))
            cv2.imwrite(os.path.join(d, f"{kind}{i:02d}.png"), np.vstack([head, out]))


# ---------------------------------------------------------------- 主流程
CURRENT_IMG = None


def run_stem(code: str, stem: str, want_images: bool = True) -> dict:
    global CURRENT_IMG
    d = os.path.join(VIZ, stem)
    meta = json.load(open(os.path.join(d, "roi.json"), encoding="utf-8"))
    img = imread_unicode(meta["source"])
    CURRENT_IMG = img
    if not want_images:
        return stem_metrics(stem)

    sd = os.path.join(DBG, stem)
    os.makedirs(sd, exist_ok=True)
    fig_original(img, meta, sd)
    fig_roi(img, meta, sd)
    for t in tuple(sorted(set(THRESHOLDS) | {SELECTED})):
        fig_threshold(img, meta, sd, t)
    info_all = fig_selected(img, meta, sd)
    total_stripes = fig_edge(img, meta, sd, info_all)
    bands = fig_bands(img, meta, sd)
    fig_plates(img, meta, sd)

    m = stem_metrics(stem)
    m["selected"] = SELECTED
    m["stripes_removed_total"] = total_stripes
    m["bands_after_clean"] = bands
    with open(os.path.join(sd, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)
    return m


def main() -> int:
    args = sys.argv[1:]
    mode = args[0] if args else "metrics"
    pick = None
    if "--stem" in args:
        pick = args[args.index("--stem") + 1]
    thresholds = THRESHOLDS
    if "--ts" in args:
        thresholds = tuple(int(x) for x in args[args.index("--ts") + 1].split(","))

    print(f"选用阈值 t={SELECTED}，内缩 INSET={inkmask.INSET}px，细条判据 "
          f"(thin<={inkmask.STRIPE_MAX_THIN}px & span>={inkmask.STRIPE_MIN_SPAN:.0%} of plate side)")
    results = []
    for code, stem in STEMS:
        if pick and pick.upper() != code and pick != stem:
            continue
        if mode == "all":
            r = run_stem(code, stem, want_images=True)
        else:
            r = stem_metrics(stem, thresholds)
        results.append(r)
        if mode == "all":
            print(f"  {code} -> {os.path.join(DBG, stem)}")
    if mode == "metrics":
        print_table(results, thresholds)
        os.makedirs(DBG, exist_ok=True)
        with open(os.path.join(DBG, "metrics_all.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
