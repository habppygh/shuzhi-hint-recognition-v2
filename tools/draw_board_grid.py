#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
在数织截图上绘制棋盘 16 条横线 + 16 条竖线（红色），用于人工检查棋盘定位精度。

做法（不修改 src/ 冻结模块）：
  1. 用现有 layout.detect_layout() 找到 15×15 棋盘的格色区域（左上/右下锚点）。
  2. 在棋盘内部做投影，逐条定位 14 条内部横/竖网格线中心（允许红色标注线覆盖）。
  3. 在棋盘外沿做棕色边框检测，定位 4 条外边框中心。
  4. 用 16 条横线 + 16 条竖线画红色覆盖图，并打印各线坐标与间距。

用法：
  python tools/draw_board_grid.py <截图路径> [输出路径]
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import layout  # noqa: E402

CELL_BGR = np.array([222, 239, 238], np.int16)
N_LINES = 16
N_INNER = 14


def _run_centers(scores: np.ndarray, offset: int, thr: float = 0.55) -> list[float]:
    """取 scores 中连续 >thr 的峰，返回每个峰的加权中心（加 offset 还原坐标）。"""
    out = []
    start = None
    for i, v in enumerate(scores):
        if v > thr and start is None:
            start = i
        elif v <= thr and start is not None:
            seg = scores[start:i]
            xs = np.arange(start, i, dtype=np.float64)
            out.append(float((xs * seg).sum() / seg.sum()) + offset)
            start = None
    if start is not None:
        seg = scores[start:]
        xs = np.arange(start, len(scores), dtype=np.float64)
        out.append(float((xs * seg).sum() / seg.sum()) + offset)
    return out


def _outer_border_center(img: np.ndarray, board: dict):
    """检测四条棕色外边框的中心；失败返回 None。"""
    im = img.astype(np.int16)
    B, G, R = im[:, :, 0], im[:, :, 1], im[:, :, 2]
    brown = ((R < 195) & (G < 175) & (B < 175) &
             ((R - G) >= 10) & ((G - B) >= 10))

    bx, by, bx1, by1 = board["x"], board["y"], board["x1"], board["y1"]
    y_a, y_b = by + 12, by1 - 12
    x_a, x_b = bx + 12, bx1 - 12

    def find_1d(sig, lo, hi, approx):
        lo = max(0, lo)
        hi = min(len(sig) - 1, hi)
        seg = sig[lo:hi + 1]
        runs = _run_centers(seg, lo, 0.5)
        if not runs:
            return None
        return min(runs, key=lambda c: abs(c - approx))

    cs = brown[y_a:y_b, :].mean(axis=0)
    rs = brown[:, x_a:x_b].mean(axis=1)
    left = find_1d(cs, bx - 8, bx + 6, bx - 1)
    right = find_1d(cs, bx1 - 6, bx1 + 12, bx1 + 2)
    top = find_1d(rs, by - 8, by + 6, by - 1)
    bottom = find_1d(rs, by1 - 6, by1 + 12, by1 + 2)
    if None in (left, right, top, bottom):
        return None
    return float(left), float(right), float(top), float(bottom)


def detect_grid_lines(img: np.ndarray):
    """返回 dict：board/竖线坐标/横线坐标/方法说明。"""
    L = layout.detect_layout(img)
    b = L.get("board")
    if not b:
        raise RuntimeError("layout.detect_layout 未找到棋盘: %s" % L.get("error"))
    bx, by, bx1, by1 = b["x"], b["y"], b["x1"], b["y1"]

    im = img.astype(np.int16)
    notcell = (np.abs(im - CELL_BGR).max(axis=2) > 25)
    # 只在棋盘内部（避开外边框）做投影，检测 14 条内部线
    y_a, y_b = by + 12, by1 - 12
    x_a, x_b = bx + 12, bx1 - 12
    vs = notcell[y_a:y_b, bx:bx1 + 1].mean(axis=0)
    hs = notcell[by:by1 + 1, x_a:x_b].mean(axis=1)
    v_in = _run_centers(vs, bx, 0.55)
    h_in = _run_centers(hs, by, 0.55)
    # 过滤过宽的异常峰（正常线宽 1~6px）
    v_in = [c for c in v_in if bx + 3 < c < bx1 - 3]
    h_in = [c for c in h_in if by + 3 < c < by1 - 3]

    outer = _outer_border_center(img, b)
    used = "projection+measured-border"
    if len(v_in) == N_INNER and len(h_in) == N_INNER and outer:
        left, right, top, bottom = outer
        xs = [left] + sorted(v_in) + [right]
        ys = [top] + sorted(h_in) + [bottom]
    else:
        # 兜底：直接用 layout 的格色框做等分（较粗，仅保证能画）
        used = "uniform-from-board(fallback)"
        xs = [bx + i * (b["w"] / 15.0) for i in range(N_LINES)]
        ys = [by + i * (b["h"] / 15.0) for i in range(N_LINES)]
        if outer:
            xs[0], xs[15] = outer[0], outer[1]
            ys[0], ys[15] = outer[2], outer[3]

    return {
        "layout": L,
        "board_cell_color": b,
        "xs": xs,
        "ys": ys,
        "method": used,
        "interior_found": [len(v_in), len(h_in)],
    }


def draw_red_grid(img: np.ndarray, xs: list[float], ys: list[float], thickness: int = 2) -> np.ndarray:
    vis = img.copy()
    red = (0, 0, 255)  # BGR
    y0 = int(round(ys[0]))
    y1 = int(round(ys[-1]))
    x0 = int(round(xs[0]))
    x1 = int(round(xs[-1]))
    for i, x in enumerate(xs):
        xi = int(round(x))
        cv2.line(vis, (xi, y0), (xi, y1), red, thickness, cv2.LINE_AA)
    for j, y in enumerate(ys):
        yj = int(round(y))
        cv2.line(vis, (x0, yj), (x1, yj), red, thickness, cv2.LINE_AA)
    return vis


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print("用法: python tools/draw_board_grid.py <截图路径> [输出路径]")
        return 2
    src = args[0]
    out = args[1] if len(args) > 1 else os.path.splitext(src)[0] + "_grid_red.png"

    img = layout.imread_unicode(src)
    if img is None:
        print("读取失败:", src)
        return 1

    res = detect_grid_lines(img)
    xs, ys = res["xs"], res["ys"]
    vis = draw_red_grid(img, xs, ys, thickness=2)
    ok, buf = cv2.imencode(".png", vis)
    if not ok:
        print("编码输出失败")
        return 1
    buf.tofile(out)

    print("image:", src, "size:", img.shape[1], "x", img.shape[0])
    print("method:", res["method"], "interior_lines_found(V,H):", res["interior_found"])
    b = res["board_cell_color"]
    print("layout board(cell-color): x0=%d y0=%d x1=%d y1=%d w=%d h=%d" %
          (b["x"], b["y"], b["x1"], b["y1"], b["w"], b["h"]))
    print("grid corners (line centers): TL=(%.2f, %.2f)  BR=(%.2f, %.2f)" %
          (xs[0], ys[0], xs[-1], ys[-1]))
    print("vertical x (%d):" % len(xs), " ".join("%.2f" % v for v in xs))
    print("horizontal y (%d):" % len(ys), " ".join("%.2f" % v for v in ys))
    print("v spacings:", " ".join("%.2f" % v for v in np.diff(xs)))
    print("h spacings:", " ".join("%.2f" % v for v in np.diff(ys)))
    print("v pitch mean=%.3f min=%.2f max=%.2f" % (np.diff(xs).mean(), np.diff(xs).min(), np.diff(xs).max()))
    print("h pitch mean=%.3f min=%.2f max=%.2f" % (np.diff(ys).mean(), np.diff(ys).min(), np.diff(ys).max()))
    print("output:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())