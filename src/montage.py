"""把某张图 30 块提示板分成小组拼图，放大便于人工核对（只做可视化，不改原图）。

用法：python src/montage.py [stem]     默认 stem = 第16关
      python src/montage.py MuMu-20261211-230729-516
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = r"D:\shuzhi"
OUT = os.path.join(ROOT, "out", "visualizations")
PAD = 8


def montage(img, items, tag, scale, path):
    tiles = []
    for i, p in enumerate(items):
        crop = img[p["y"]:p["y"] + p["h"], p["x"]:p["x"] + p["w"]]
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        canvas = np.full((crop.shape[0] + 30, crop.shape[1], 3), 35, np.uint8)
        canvas[30:] = crop
        cv2.putText(canvas, f"{tag}{i}", (3, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(canvas)
    hh = max(t.shape[0] for t in tiles)
    total_w = sum(t.shape[1] for t in tiles) + PAD * (len(tiles) + 1)
    out = np.full((hh + 2 * PAD, total_w, 3), 35, np.uint8)
    x = PAD
    for t in tiles:
        out[PAD:PAD + t.shape[0], x:x + t.shape[1]] = t
        x += t.shape[1] + PAD
    cv2.imwrite(path, out)
    print(os.path.basename(path), out.shape[1], "x", out.shape[0])


def main():
    stem = sys.argv[1] if len(sys.argv) > 1 else "MuMu-20261211-035706-099"
    d = os.path.join(OUT, stem)
    with open(os.path.join(d, "roi.json"), encoding="utf-8") as f:
        meta = json.load(f)
    img = cv2.imread(meta["source"], cv2.IMREAD_COLOR)
    rows, cols = meta["row_plates"], meta["col_plates"]
    for g in range(3):
        montage(img, cols[g * 5:(g + 1) * 5], "C", 4, os.path.join(d, f"cols_g{g}_x4.png"))
    for g in range(2):
        montage(img, rows[g * 8:(g + 1) * 8], "R", 3, os.path.join(d, f"rows_g{g}_x3.png"))


if __name__ == "__main__":
    main()
