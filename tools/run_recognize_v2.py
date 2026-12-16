# -*- coding: utf-8 -*-
"""数织提示识别 v2：冻结 M3-B.1 直接复用 + 新增“按字距(advance)分组”一步。

改版依据（全部来自现有真实样本）：
  · 15×15 字体：两位数内部 advance = 12px（095555 R12 的 "11"）、13px（S16/S54 的 "11"）；
    独立线索之间 advance = 17~25px（本批 input_new / 083354 / 095555 逐板实测）；
    → 取阈值 16：advance ≤ 16 归为同一条线索（拼成多位数），否则另起一条线索。
  · 不能改用 edge_gap：本批 095555 R11 "1 4 1 3 1" gap=6，094514/094826/095133 也存在 gap=16 的 "1 1"
    独立线索，而 11 内部 gap=1~2，单看 gap 不稳（与仓库 TD-10 一致）。
  · 10×10 字体（额外观察，冻结 layout 只认 15×15）：独立线索 advance = 30~37，列轴 45，无两位数内部样本。
  · 列轴（垂直）：现有样本 advance = 30（15×15）或 45（10×10）；无垂直两位数样本，阈值沿用 16，未经验证，仅作占位。

不改的部分：layout / inkmask / char_bands / N1 归一化 / 1-NN(Hamming) 全部直接调用 repo/03_src 冻结实现，
不改任何阈值、模板、参数。分类器输出仍原样保留（如模板缺失导致的 9→8、6→8 不在本次改动范围）。

2026-12-16 补丁：S16 模板库缺数字 9，导致 9→8/9→0。已仅在 templates/digits/9/ 增加 2 份 N1 模板
（来源 MuMu-20261216-141952-905.png，见 docs/missing9_patch.md）；本脚本的切割/分组/分类函数未改。
2026-12-16 补丁2：旧模板8右侧被ROI裁切，导致6→8。已删除残缺8模板，改用顶部列板完整8模板2份
（第23关C04、第20关C04，见 docs/missing8_patch.md）；模板总数97，脚本函数未改。
2026-12-16 补丁3：补充 6/7 各 6 份干净模板（见 docs/missing67_and_two_digit10_patch.md）；
并新增两位数整块模板类 `10`（templates/digits/10，2 份，处理粘连成单块的 10）。
load_templates 改为扫描 templates/digits 下全部数字目录（0~13，现有 0~11、13），切割/分组/距离未改。
2026-12-16 补丁4：第24关顶部列板竖直两位数 11/13 被 10 模板误匹配；新增整块模板类 `11`（2份）、
`13`（1份），模板总数 111→114；第24关 30/30，6图150板仍 150/150，第23关 30/30。
"""
import os, sys, json, glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

import cv2
import numpy as np
import layout
import inkmask
import char_bands as CB
import m3_templates as T

ADV_MERGE_MAX = 16.0   # TD-10 + 本批样本：双位数内部 12~13，独立线索 17~25
TPL_DIR = os.path.join(ROOT, "templates", "digits")
OUT_DIR = os.path.join(ROOT, "results")

IMG_DIR = os.path.join(ROOT, "samples")

CASES = [
    # id, 图片, 是否之前给过的图
    ("A_input_new", os.path.join(IMG_DIR, "level18_crop.png"), True),
    ("B_083354", os.path.join(IMG_DIR, "level18.png"), False),
    ("C_094514", os.path.join(IMG_DIR, "level19_10x10.png"), False),
    ("D_094826", os.path.join(IMG_DIR, "level20_10x10.png"), False),
    ("E_095133", os.path.join(IMG_DIR, "level21_10x10.png"), False),
    ("F_095555", os.path.join(IMG_DIR, "level22.png"), True),
]

# 目视真值（人工逐块读图；空白/未填状态不影响线索；A/B 同第18关，F 第22关，C/D/E 第19/20/21关 10×10）
GT = {
    "A_input_new": {
        "col": ["2 2", "6", "2 3", "5 4", "1 3 4", "5 6", "6 2", "2 3 2", "2 1 6",
                "2 1 1 4", "6 5", "3 3", "2 5 4", "1 1 4 3", "5 2 1"],
        "row": ["6", "9", "1 2 1", "4 1 1 1 1", "1 3 1 1 1", "5 5", "7 2", "3 1 4",
                "3 2 1 1", "3 6 2", "1 4 1 1 2", "6 3 1", "6 1 2", "5 1 2", "1 1 3"],
    },
    "B_083354": {
        "col": ["2 2", "6", "2 3", "5 4", "1 3 4", "5 6", "6 2", "2 3 2", "2 1 6",
                "2 1 1 4", "6 5", "3 3", "2 5 4", "1 1 4 3", "5 2 1"],
        "row": ["6", "9", "1 2 1", "4 1 1 1 1", "1 3 1 1 1", "5 5", "7 2", "3 1 4",
                "3 2 1 1", "3 6 2", "1 4 1 1 2", "6 3 1", "6 1 2", "5 1 2", "1 1 3"],
    },
    "C_094514": {
        "col": ["3 3", "3 3", "1 4 2", "2 3 2", "2 3 1", "1 4 2", "6 2", "6 2", "3 1 2", "1"],
        "row": ["1 1", "2 2", "2 2 3", "3 4", "9", "6", "7", "2", "10", "4 4"],
    },
    "D_094826": {
        "col": ["3 1", "9", "3 4", "3 4", "8", "1 1", "1 4", "2 1 1", "1 1 6", "2 1 1"],
        "row": ["2 1", "3 1 1", "5 3", "2 1 1", "2 1 3", "1 1 1", "6 1", "4 1 1", "4 1 1", "10"],
    },
    "E_095133": {
        "col": ["3", "6", "2 2 1", "4 2", "8", "8", "4 2", "2 2 1", "6", "3"],
        "row": ["2 2", "3 3", "3 2 3", "1 4 1", "8", "8", "4", "1 2 1", "4", "4"],
    },
    "F_095555": {
        "col": ["3 7 1", "2 6 2", "1 5 3", "4 4", "4 4", "4 3 1", "4 4 1", "3 2 3", "2 7",
                "1 3 3", "2 3 4", "4 4", "1 2 4", "4 2 1", "4 3 4"],
        "row": ["3 4 1", "2 4 2", "1 4 3", "4 1 2", "4 4", "4 2", "4 2", "3 3 1", "3 3 2",
                "2 4 3", "2 5 2", "1 4 1 3 1", "1 11 1", "4 5 1", "4 6 2"],
    },
}


def load_templates():
    tpls = []
    for dn in sorted(os.listdir(TPL_DIR), key=lambda s: (0, int(s)) if s.isdigit() else (1, s)):
        if not dn.isdigit():
            continue
        d = int(dn)
        dd = os.path.join(TPL_DIR, dn)
        if not os.path.isdir(dd):
            continue
        for fn in sorted(os.listdir(dd)):
            if not fn.endswith("_norm.png"):
                continue
            m = cv2.imdecode(np.fromfile(os.path.join(dd, fn), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                tpls.append((d, fn.replace("_norm.png", ""), m > 127))
    return tpls


def d_hamming(a, b):
    return float(np.mean(a != b))


def tight_bbox(mask, axis, s, e):
    sub = mask[:, s:e + 1] if axis == "x" else mask[s:e + 1, :]
    ys = np.where(sub.any(axis=1))[0]
    xs = np.where(sub.any(axis=0))[0]
    return sub[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]


def group_by_advance(starts, adv_max=ADV_MERGE_MAX):
    """按相邻起点距离把字块分组成线索；返回 [[idx,...], ...]"""
    if not starts:
        return []
    groups, cur = [], [0]
    for j in range(1, len(starts)):
        if (starts[j] - starts[j - 1]) <= adv_max:
            cur.append(j)
        else:
            groups.append(cur)
            cur = [j]
    groups.append(cur)
    return groups


def run_plate(img, plate, axis, tpls):
    roi, rx0, ry0 = inkmask.plate_roi(img, plate)
    mask, info = inkmask.clean_mask(roi)
    prof = mask.any(axis=0) if axis == "x" else mask.any(axis=1)
    bands = CB.runs(prof)
    glyphs = []
    for (s, e) in bands:
        sub = tight_bbox(mask, axis, s, e)
        norm = T.normalize(sub.astype(bool), "N1_h24_center")
        nb = norm > 0
        ds = sorted([(d_hamming(nb, t[2]), t[0]) for t in tpls])
        gx0 = rx0 + (s if axis == "x" else 0)
        gy0 = ry0 + (0 if axis == "x" else s)
        gw = sub.shape[1] if axis == "x" else sub.shape[0]
        gh = sub.shape[0] if axis == "x" else sub.shape[1]
        glyphs.append({
            "s": int(s), "e": int(e), "start": int(s),
            "w": int(sub.shape[1]), "h": int(sub.shape[0]),
            "pred": int(ds[0][1]), "d1": round(ds[0][0], 6),
            "img_bbox": [int(gx0), int(gy0), int(gw), int(gh)],
            "ink_px": int(sub.sum()),
        })
    starts = [g["start"] for g in glyphs]
    groups = group_by_advance(starts)
    advs = [starts[j] - starts[j - 1] for j in range(1, len(starts))]
    gaps = [glyphs[j]["s"] - glyphs[j - 1]["e"] - 1 for j in range(1, len(glyphs))]
    clues = []
    for g in groups:
        digits = [glyphs[j]["pred"] for j in g]
        text = "".join(str(d) for d in digits)
        val = int(text)
        multi = (len(g) > 1) or any(d >= 10 for d in digits)
        clues.append({
            "text": text, "glyph_idx": g,
            "advances_inside": [advs[j - 1] for j in g[1:]] if len(g) > 1 else [],
            "two_digit": multi,
            "valid_two_digit": (10 <= val <= 15) if multi else True,
        })
    old_clues = [str(g["pred"]) for g in glyphs]                       # 改版前：每个字块一条线索
    new_clues = [c["text"] for c in clues]                             # 改版后
    return {
        "band_count": len(glyphs), "glyphs": glyphs,
        "advances": advs, "edge_gaps": gaps,
        "old_clues": old_clues, "new_clues": new_clues,
        "groups": groups, "clues": clues,
        "residue": len(info["residue"]),
    }


def norm_space(s):
    return " ".join(s.split())


def score(case_id, res):
    gt = GT[case_id]
    total = exact_old = exact_new = 0
    wrong_new = []
    changed = []
    for kind in ("col", "row"):
        for i, p in enumerate(res["plates"][kind]):
            g = norm_space(gt[kind][i])
            old = norm_space(" ".join(p["old_clues"]))
            new = norm_space(" ".join(p["new_clues"]))
            total += 1
            exact_old += (old == g)
            exact_new += (new == g)
            if old != new:
                changed.append({"kind": kind, "i": i, "old": old, "new": new, "gt": g})
            if new != g:
                wrong_new.append({"kind": kind, "i": i, "pred": new, "gt": g})
    return {"plates": total, "exact_old": exact_old, "exact_new": exact_new,
            "changed": changed, "wrong_new": wrong_new}


def draw_plate_groups(img, plate, axis, res, path, scale=2):
    x, y, w, h = int(plate["x"]), int(plate["y"]), int(plate["w"]), int(plate["h"])
    crop = cv2.resize(img[y:y + h, x:x + w], None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    canvas = np.full((crop.shape[0] + 30, crop.shape[1], 3), 30, np.uint8)
    canvas[30:] = crop
    colors = [(0, 220, 0), (0, 140, 255), (255, 160, 0), (180, 0, 255)]
    for gi, g in enumerate(res["groups"]):
        c = colors[gi % len(colors)]
        for j in g:
            gb = res["glyphs"][j]["img_bbox"]
            x0 = (gb[0] - x) * scale
            y0 = 30 + (gb[1] - y) * scale
            cv2.rectangle(canvas, (x0, y0), (x0 + gb[2] * scale, y0 + gb[3] * scale), c, 2)
        gb0 = res["glyphs"][g[0]]["img_bbox"]
        gb1 = res["glyphs"][g[-1]]["img_bbox"]
        cx0 = (gb0[0] - x) * scale
        cx1 = (gb1[0] + gb1[2] - x) * scale
        cv2.putText(canvas, "".join(str(res["glyphs"][j]["pred"]) for j in g),
                    (cx0, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2, cv2.LINE_AA)
    cv2.imencode(".png", canvas)[1].tofile(path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    tpls = load_templates()
    all_res = {"adv_merge_max": ADV_MERGE_MAX, "template_count": len(tpls), "cases": {}}
    summary_lines = []
    for cid, path, given in CASES:
        img = layout.imread_unicode(path)
        if img is None:
            print("READ FAIL", path)
            continue
        L = layout.detect_layout(img)
        res = {"file": os.path.basename(path), "size": [img.shape[1], img.shape[0]],
               "layout_ok": bool(L.get("ok")), "board": L.get("board"),
               "n_plates": [len(L.get("col_plates", [])), len(L.get("row_plates", []))],
               "plates": {"col": [], "row": []}}
        for kind, axis in (("col", "y"), ("row", "x")):
            for i, pl in enumerate(L.get(kind + "_plates", [])):
                r = run_plate(img, pl, axis, tpls)
                r["i"] = i
                r["plate"] = {k: int(pl[k]) for k in ("x", "y", "w", "h")}
                res["plates"][kind].append(r)
        sc = score(cid, res)
        res["score"] = sc
        all_res["cases"][cid] = res

        print("=" * 100)
        print("%s  %s  %dx%d  layout_ok=%s  plates=%d+%d  (之前给过=%s)" % (
            cid, os.path.basename(path), res["size"][0], res["size"][1], res["layout_ok"],
            res["n_plates"][0], res["n_plates"][1], given))
        for kind in ("col", "row"):
            print("  [%s]" % ("顶部列板 -> 列线索" if kind == "col" else "左侧行板 -> 行线索"))
            for r in res["plates"][kind]:
                tag = ("C" if kind == "col" else "R") + "%02d" % r["i"]
                old_s = " ".join(r["old_clues"])
                new_s = " ".join(r["new_clues"])
                mark = "" if old_s == new_s else "   <== CHANGED (was: %s)" % old_s
                print("   %s | %-16s | bands=%d adv=%s%s" % (tag, new_s, r["band_count"], r["advances"], mark))
        print("  score: plates=%d  old_exact=%d  new_exact=%d  changed=%d" % (
            sc["plates"], sc["exact_old"], sc["exact_new"], len(sc["changed"])))
        for ch in sc["changed"]:
            print("   CHANGED: %s%02d  %s -> %s  (gt: %s)" % (
                "C" if ch["kind"] == "col" else "R", ch["i"], ch["old"], ch["new"], ch["gt"]))
        for wr in sc["wrong_new"]:
            print("   still wrong: %s%02d  pred=%s  gt=%s" % (
                "C" if wr["kind"] == "col" else "R", wr["i"], wr["pred"], wr["gt"]))
        if cid == "F_095555":
            draw_plate_groups(img, res["plates"]["row"][12]["plate"], "x", res["plates"]["row"][12],
                              os.path.join(OUT_DIR, "F_095555_R12_grouped.png"), 3)
        summary_lines.append("%s | %dx%d | layout_ok=%s | 板 %d+%d | 板级正确 旧 %d/%d → 新 %d/%d | 分组改动 %d 块" % (
            cid, res["size"][0], res["size"][1], res["layout_ok"], res["n_plates"][0], res["n_plates"][1],
            sc["exact_old"], sc["plates"], sc["exact_new"], sc["plates"], len(sc["changed"])))

    with open(os.path.join(OUT_DIR, "v2_results.json"), "w", encoding="utf-8") as f:
        json.dump(all_res, f, ensure_ascii=False, indent=1)
    print("=" * 100)
    print("SUMMARY")
    for s in summary_lines:
        print("  " + s)
    print("saved", os.path.join(OUT_DIR, "v2_results.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())