"""
调试工具：把指定提示板的笔画掩膜打成 ASCII 图，用于核对字形、粘连、间距。

用法：
    python src/inspect_ascii.py R 8 10 14      # 行提示板第 8/10/14 块（0 起）
    python src/inspect_ascii.py C 6            # 列提示板第 6 块
"""
import json
import os
import sys

import cv2
import numpy as np

VIZ = r"D:\shuzhi\out\visualizations"
ROOT = r"D:\shuzhi"
INSET = 2


def ink(roi):
    b, g, r = roi[:, :, 0].astype(np.int16), roi[:, :, 1].astype(np.int16), roi[:, :, 2].astype(np.int16)
    yellow = (b <= 160) & (g >= 200) & (r >= 200)
    dark = (b <= 90) & (g <= 90) & (r <= 90)
    return (yellow | dark).astype(np.uint8)


def main():
    axis = (sys.argv[1] if len(sys.argv) > 1 else "R").upper()
    idxs = [int(v) for v in sys.argv[2:]] or [0]
    with open(os.path.join(VIZ, "phase1_roi.json"), encoding="utf-8") as f:
        meta = json.load(f)
    img = cv2.imread(os.path.join(ROOT, meta["source"]), cv2.IMREAD_COLOR)
    plates = meta["row_plates"] if axis == "R" else meta["col_plates"]

    for idx in idxs:
        p = plates[idx]
        x0, y0 = p["x"] + INSET, p["y"] + INSET
        roi = img[y0:p["y"] + p["h"] - INSET, x0:p["x"] + p["w"] - INSET]
        m = ink(roi)
        print(f"\n=== {axis}{idx:02d}  x0={x0} y0={y0}  size={roi.shape[1]}x{roi.shape[0]} ===")
        print("     " + "".join(str((x0 + i) % 10) for i in range(m.shape[1])))
        for y in range(m.shape[0]):
            print(f"{y0 + y:5d}" + "".join("#" if v else "." for v in m[y]))


if __name__ == "__main__":
    main()
