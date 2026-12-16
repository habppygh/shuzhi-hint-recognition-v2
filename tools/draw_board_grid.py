#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
在数织截图上绘制棋盘网格线（红色），自动识别 N×N（10×10 / 15×15 等），用于检查棋盘定位精度。

做法（不修改 src/ 冻结模块）：
  1. 用现有 layout.detect_layout() 找到棋盘的近似区域（作为搜索范围，不假设 N=15）。
  2. 在棋盘内部统计「棕色网格线 + 红色标注线」像素在每一列/每一行的覆盖率：
     贯穿整个棋盘的线覆盖率 >0.55，而单个已填格子的覆盖率远低于该阈值。
  3. 取覆盖率峰值，自动得到竖线数、横线数；要求横竖数量一致，N = 线数 - 1。
  4. 叠加红色网格线并打印 N、每条线坐标、间距，便于核对精度。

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


def _line_runs(score: np.ndarray, lo: int, hi: int, thr: float = 0.55,
               max_width: int = 11):
    """在 score[lo..hi] 里找连续 >thr 的峰（宽度≤max_width），返回加权中心。"""
    lo = max(0, lo)
    hi = min(len(score) - 1, hi)
    if hi < lo:
        return []
    seg = score[lo:hi + 1]
    out = []
    start = None
    for i, v in enumerate(seg):
        if v > thr and start is None:
            start = i
        elif v <= thr and start is not None:
            end = i
            if 0 < end - start <= max_width:
                w = seg[start:end]
                xs = np.arange(start, end, dtype=np.float64)
                out.append(float((xs * w).sum() / w.sum()) + lo)
            start = None
    if start is not None:
        end = len(seg)
        if 0 < end - start <= max_width:
            w = seg[start:end]
            xs = np.arange(start, end, dtype=np.float64)
            out.append(float((xs * w).sum() / w.sum()) + lo)
    return out


def detect_grid_lines(img: np.ndarray):
    """返回 dict：N / 竖线坐标 xs / 横线坐标 ys / 方法说明。"""
    h, w = img.shape[:2]
    L = layout.detect_layout(img)
    b = L.get("board")
    if not b:
        raise RuntimeError("layout.detect_layout 未找到棋盘: %s" % L.get("error"))
    bx, by, bx1, by1 = b["x"], b["y"], b["x1"], b["y1"]

    im = img.astype(np.int16)
    B, G, R = im[:, :, 0], im[:, :, 1], im[:, :, 2]
    # 棕色网格线（含抗锯齿像素）：R<195、G<175、B<175，且偏棕
    brown = ((R < 195) & (G < 175) & (B < 175) &
             ((R - G) >= 10) & ((G - B) >= 10))
    # 用户手画的红线（例如用于示范网格位置）
    red = (R > 200) & (G < 90) & (B < 90)
    ev = (brown | red).astype(np.float32)

    # 扫描带：避开外边框附近的干扰，横向/纵向各向内缩 20px；只做投影，不受已填格子影响
    ya, yb = max(0, by + 20), min(h, by1 - 20)
    xa, xb = max(0, bx + 20), min(w, bx1 - 20)
    if yb <= ya or xb <= xa:
        raise RuntimeError("棋盘区域过小，无法扫描网格线: board=%s" % b)

    vs = ev[ya:yb, :].mean(axis=0)   # 每一列在棋盘内部行上的覆盖率
    hs = ev[:, xa:xb].mean(axis=1)   # 每一行在棋盘内部列上的覆盖率
    x_lo, x_hi = max(0, bx - 25), min(w - 1, bx1 + 25)
    y_lo, y_hi = max(0, by - 25), min(h - 1, by1 + 25)
    xs = _line_runs(vs, x_lo, x_hi)
    ys = _line_runs(hs, y_lo, y_hi)

    if len(xs) >= 4 and len(xs) == len(ys):
        n = len(xs) - 1
        method = "projection-evidence"
    else:
        # 兜底：用提示板块数推 N，再在格色框内等分（仅在投影异常时使用）
        nc = len(L.get("col_plates", []))
        nr = len(L.get("row_plates", []))
        n = nc if nc == nr and n >= 2 else 15
        xs = [bx + i * (b["w"] / float(n)) for i in range(n + 1)]
        ys = [by + i * (b["h"] / float(n)) for i in range(n + 1)]
        method = "uniform-fallback"
        if not (len(L.get("col_plates", [])) == n and len(L.get("row_plates", [])) == n):
            method += "(GUESS n=%d from board)" % n

    return {
        "layout": L,
        "board_cell_color": b,
        "n": n,
        "xs": xs,
        "ys": ys,
        "method": method,
        "raw_counts": [len(xs), len(ys)],
    }


def draw_red_grid(img: np.ndarray, xs: list[float], ys: list[float], thickness: int = 2) -> np.ndarray:
    vis = img.copy()
    red = (0, 0, 255)  # BGR
    y0 = int(round(ys[0]))
    y1 = int(round(ys[-1]))
    x0 = int(round(xs[0]))
    x1 = int(round(xs[-1]))
    for x in xs:
        xi = int(round(x))
        cv2.line(vis, (xi, y0), (xi, y1), red, thickness, cv2.LINE_AA)
    for y in ys:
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
    n, xs, ys = res["n"], res["xs"], res["ys"]
    vis = draw_red_grid(img, xs, ys, thickness=2)
    ok, buf = cv2.imencode(".png", vis)
    if not ok:
        print("编码输出失败")
        return 1
    buf.tofile(out)

    print("image:", src, "size:", img.shape[1], "x", img.shape[0])
    print("grid:", "%dx%d" % (n, n), "| method:", res["method"])
    b = res["board_cell_color"]
    print("layout board(cell-color/derived): x0=%d y0=%d x1=%d y1=%d w=%d h=%d" %
          (b["x"], b["y"], b["x1"], b["y1"], b["w"], b["h"]))
    print("grid outer corners (line centers): TL=(%.2f, %.2f)  BR=(%.2f, %.2f)" %
          (xs[0], ys[0], xs[-1], ys[-1]))
    print("vertical x (%d):" % len(xs), " ".join("%.2f" % v for v in xs))
    print("horizontal y (%d):" % len(ys), " ".join("%.2f" % v for v in ys))
    dv = np.diff(xs)
    dh = np.diff(ys)
    print("v pitch mean=%.3f min=%.2f max=%.2f" % (dv.mean(), dv.min(), dv.max()))
    print("h pitch mean=%.3f min=%.2f max=%.2f" % (dh.mean(), dh.min(), dh.max()))
    print("output:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())