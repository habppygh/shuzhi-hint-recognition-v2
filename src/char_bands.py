"""
投影法字符切分 + 字距（advance）测量 —— 通用版，任何关卡的任意提示板

只测量，不识别数字、不做分组决策。

输入：out/visualizations/<stem>/roi.json（由 roi.py 生成）
输出：out/visualizations/<stem>/char_bands.json
      out/visualizations/<stem>/bands_rows.png / bands_cols.png

用法：python src/char_bands.py <stem>
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

from inkmask import INSET, clean_mask
from layout import imread_unicode

ROOT = r"D:\shuzhi"
OUT = os.path.join(ROOT, "out", "visualizations")


def ink_mask(roi: np.ndarray) -> np.ndarray:
    """笔画掩膜（M2 起统一由 inkmask 提供：非底板即笔画 + 去贴边细条）。

    历史：早期是"亮黄填充 或 近黑描边"双阈值，在 S54 上出现 1px 空洞把单个 "1" 切成两块（TD-16）。
    改用"非底板即笔画"后仍留一个问题：t=20 会在笔画内部打穿大量针眼（S16 实测 102 个孔洞，
    而真实字形孔洞只有 16 个），所以在 M2 把阈值下调到 12（平台区中位）并加残渣清理（TD-20）。
    """
    m, _info = clean_mask(roi)
    return m


def runs(profile: np.ndarray) -> list[tuple[int, int]]:
    out, start = [], None
    for i, v in enumerate(profile):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(profile) - 1))
    return out


def analyze(plate: dict, img: np.ndarray, axis: str) -> dict:
    x0, y0 = plate["x"] + INSET, plate["y"] + INSET
    x1, y1 = plate["x"] + plate["w"] - INSET, plate["y"] + plate["h"] - INSET
    roi = img[y0:y1, x0:x1]
    mask = ink_mask(roi)
    prof = mask.any(axis=0) if axis == "x" else mask.any(axis=1)
    bands = runs(prof)
    origin = x0 if axis == "x" else y0

    glyphs = []
    for s, e in bands:
        sub = mask[:, s:e + 1] if axis == "x" else mask[s:e + 1, :]
        cross = runs(sub.any(axis=0) if axis == "x" else sub.any(axis=1))
        glyphs.append({"a0": int(origin + s), "a1": int(origin + e), "w": int(e - s + 1),
                       "cross0": int(cross[0][0]), "cross1": int(cross[-1][1]), "ink": int(sub.sum())})

    steps = []
    for p, q in zip(glyphs, glyphs[1:]):
        steps.append({"advance": int(q["a0"] - p["a0"]),
                      "edge_gap": int(q["a0"] - p["a1"] - 1),
                      "pair": (p["a0"], q["a0"])})
    return {"bands": glyphs, "steps": steps}


def draw_rows(img, plates, analyses, scale, path):
    tiles = []
    for i, (p, a) in enumerate(zip(plates, analyses)):
        crop = cv2.resize(img[p["y"]:p["y"] + p["h"], p["x"]:p["x"] + p["w"]], None,
                          fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        canvas = np.full((crop.shape[0] + 34, crop.shape[1], 3), 30, np.uint8)
        canvas[34:] = crop
        cv2.putText(canvas, f"R{i}", (3, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 1, cv2.LINE_AA)
        for g in a["bands"]:
            cv2.rectangle(canvas, ((g["a0"] - p["x"]) * scale, 34 + (g["cross0"] - p["y"]) * scale),
                          ((g["a1"] - p["x"] + 1) * scale, 34 + (g["cross1"] - p["y"] + 1) * scale), (0, 255, 0), 1)
        for s in a["steps"]:
            sx, ex = (s["pair"][0] - p["x"]) * scale, (s["pair"][1] - p["x"]) * scale
            cv2.putText(canvas, str(s["advance"]), (min(sx, ex) + 2, 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
        tiles.append(canvas)
    wmax = max(t.shape[1] for t in tiles)
    out = np.full((sum(t.shape[0] + 6 for t in tiles) + 6, wmax, 3), 30, np.uint8)
    y = 6
    for t in tiles:
        out[y:y + t.shape[0], 0:t.shape[1]] = t
        y += t.shape[0] + 6
    cv2.imwrite(path, out)


def draw_cols(img, plates, analyses, scale, path):
    tiles = []
    for i, (p, a) in enumerate(zip(plates, analyses)):
        crop = cv2.resize(img[p["y"]:p["y"] + p["h"], p["x"]:p["x"] + p["w"]], None,
                          fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        canvas = np.full((crop.shape[0] + 30, crop.shape[1] + 26, 3), 30, np.uint8)
        canvas[30:, 26:] = crop
        cv2.putText(canvas, f"C{i}", (2, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        for g in a["bands"]:
            gy0, gy1 = 30 + (g["a0"] - p["y"]) * scale, 30 + (g["a1"] - p["y"] + 1) * scale
            cv2.rectangle(canvas, (26 + (g["cross0"] - p["x"]) * scale, gy0),
                          (26 + (g["cross1"] - p["x"] + 1) * scale, gy1), (0, 255, 0), 1)
        for s in a["steps"]:
            sy = 30 + (s["pair"][0] - p["y"]) * scale
            cv2.putText(canvas, str(s["advance"]), (0, min(sy, canvas.shape[0] - 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1, cv2.LINE_AA)
        tiles.append(canvas)
    hmax = max(t.shape[0] for t in tiles)
    out = np.full((hmax, sum(t.shape[1] + 6 for t in tiles) + 6, 3), 30, np.uint8)
    x = 6
    for t in tiles:
        out[0:t.shape[0], x:x + t.shape[1]] = t
        x += t.shape[1] + 6
    cv2.imwrite(path, out)


def histo(name, values):
    v = np.array(values, float)
    print(f"  {name}: n={len(v)} min={v.min():.0f} max={v.max():.0f}")
    print("     " + "  ".join(f"{int(x)}px×{sum(1 for y in v if int(y) == int(x))}"
                              for x in sorted(set(int(t) for t in v))))


def main() -> int:
    stem = sys.argv[1] if len(sys.argv) > 1 else "MuMu-20261211-035706-099"
    d = os.path.join(OUT, stem)
    with open(os.path.join(d, "roi.json"), encoding="utf-8") as f:
        meta = json.load(f)
    img = imread_unicode(meta["source"])

    rows_a = [analyze(p, img, "x") for p in meta["row_plates"]]
    cols_a = [analyze(p, img, "y") for p in meta["col_plates"]]

    print(f"### {stem}")
    print("  行提示（沿 x 切字）")
    for i, a in enumerate(rows_a):
        bands = " ".join(f"[{g['a0']}-{g['a1']}:{g['w']}]" for g in a["bands"])
        steps = " ".join(f"{s['advance']}/{s['edge_gap']}" for s in a["steps"])
        print(f"   R{i:02d} {bands:46s} {steps}")
    print("  列提示（沿 y 切字，底→顶）")
    for i, a in enumerate(cols_a):
        bands = " ".join(f"[{g['a0']}-{g['a1']}:{g['w']}]" for g in list(reversed(a["bands"])))
        steps = " ".join(f"{s['advance']}/{s['edge_gap']}" for s in list(reversed(a["steps"])))
        print(f"   C{i:02d} {bands:46s} {steps}")

    row_adv = [s["advance"] for a in rows_a for s in a["steps"]]
    col_adv = [s["advance"] for a in cols_a for s in a["steps"]]
    row_gap = [s["edge_gap"] for a in rows_a for s in a["steps"]]
    col_gap = [s["edge_gap"] for a in cols_a for s in a["steps"]]
    print("  分布：")
    histo("行·advance", row_adv)
    histo("行·edge_gap", row_gap)
    histo("列·advance", col_adv)
    histo("列·edge_gap", col_gap)

    draw_rows(img, meta["row_plates"], rows_a, 3, os.path.join(d, "bands_rows.png"))
    draw_cols(img, meta["col_plates"], cols_a, 3, os.path.join(d, "bands_cols.png"))
    with open(os.path.join(d, "char_bands.json"), "w", encoding="utf-8") as f:
        json.dump({"source": meta["source"],
                   "row_plates": [{"i": i, "plate": p, **a} for i, (p, a) in enumerate(zip(meta["row_plates"], rows_a))],
                   "col_plates": [{"i": i, "plate": p, **a} for i, (p, a) in enumerate(zip(meta["col_plates"], cols_a))]},
                  f, ensure_ascii=False, indent=2)
    print("  已写出:", os.path.join(d, "bands_rows.png"), os.path.join(d, "bands_cols.png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
