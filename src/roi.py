"""
提示板 ROI 提取（通用版：任何关卡，不依赖绝对坐标）

依赖 layout.detect_layout() 提供的「以棋盘为基准」的定位结果，
在此基础上补充每块板内「数字笔画内容框」的测量。

产出（每张图一个子目录）：
    out/visualizations/<stem>/roi.json
    out/visualizations/<stem>/roi_overlay.png
    out/visualizations/<stem>/crops/*.png      （--crops 时生成）

用法：
    python src/roi.py                 # 处理三张真实截图
    python src/roi.py --crops         # 额外输出单板放大图
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

from layout import PLATE_BGR, PLATE_TOL, detect_layout, draw as draw_layout, imread_unicode

ROOT = r"D:\shuzhi"
OUT = os.path.join(ROOT, "out", "visualizations")
EDGE_INSET = 3

SAMPLES = [
    os.path.join(ROOT, "MuMu-20261211-035706-099.png"),
    os.path.join(ROOT, "new photo", "MuMu-20261211-230729-516.png"),
    os.path.join(ROOT, "new photo", "MuMu-20261211-231556-517.png"),
]


def content_bbox(img: np.ndarray, p: dict) -> dict | None:
    """板内「非底板色」像素的外接框 = 该组提示数字的整体范围（不分割、不识别）。"""
    x0, y0 = p["x"] + EDGE_INSET, p["y"] + EDGE_INSET
    x1, y1 = p["x"] + p["w"] - EDGE_INSET, p["y"] + p["h"] - EDGE_INSET
    roi = img[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    diff = np.abs(roi.astype(np.int16) - PLATE_BGR).max(axis=2)
    fg = diff > PLATE_TOL
    cols_any, rows_any = fg.any(axis=0), fg.any(axis=1)
    if not cols_any.any():
        return None
    cx, cy = np.where(cols_any)[0], np.where(rows_any)[0]
    return {
        "x0": int(x0 + cx[0]), "x1": int(x0 + cx[-1]),
        "y0": int(y0 + cy[0]), "y1": int(y0 + cy[-1]),
        "w": int(cx[-1] - cx[0] + 1), "h": int(cy[-1] - cy[0] + 1),
        "ink_px": int(fg.sum()),
    }


def analyze(img: np.ndarray) -> dict:
    L = detect_layout(img)
    for p in L.get("row_plates", []) + L.get("col_plates", []):
        p["content"] = content_bbox(img, p)

    rows, cols = L.get("row_plates", []), L.get("col_plates", [])
    align = {}
    if rows:
        r = [p["content"]["x1"] for p in rows if p.get("content")]
        align["row_content_right"] = {"min": min(r), "max": max(r), "spread": max(r) - min(r)}
        pw = [p["w"] for p in rows]
        align["row_plate_width"] = {"min": min(pw), "max": max(pw)}
    if cols:
        c = [p["content"]["y1"] for p in cols if p.get("content")]
        align["col_content_bottom"] = {"min": min(c), "max": max(c), "spread": max(c) - min(c)}
        ph = [p["h"] for p in cols]
        align["col_plate_height"] = {"min": min(ph), "max": max(ph)}
    L["alignment"] = align
    return L


def draw(img: np.ndarray, L: dict) -> np.ndarray:
    vis = draw_layout(img, L)
    for p in L.get("row_plates", []) + L.get("col_plates", []):
        cb = p.get("content")
        if cb:
            cv2.rectangle(vis, (cb["x0"], cb["y0"]), (cb["x1"], cb["y1"]), (0, 255, 255), 1)
    return vis


def main() -> int:
    want_crops = "--crops" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    all_ok = True
    for src in (args or SAMPLES):
        img = imread_unicode(src)
        if img is None:
            print("读取失败:", src)
            all_ok = False
            continue
        stem = os.path.splitext(os.path.basename(src))[0]
        d = os.path.join(OUT, stem)
        os.makedirs(d, exist_ok=True)

        L = analyze(img)
        with open(os.path.join(d, "roi.json"), "w", encoding="utf-8") as f:
            json.dump({"source": src, **L}, f, ensure_ascii=False, indent=2)
        cv2.imwrite(os.path.join(d, "roi_overlay.png"), draw(img, L))

        if want_crops:
            cd = os.path.join(d, "crops")
            os.makedirs(cd, exist_ok=True)
            h, w = img.shape[:2]
            for tag, lst in (("R", L.get("row_plates", [])), ("C", L.get("col_plates", []))):
                for i, p in enumerate(lst):
                    x0, y0 = max(0, p["x"] - 2), max(0, p["y"] - 2)
                    x1, y1 = min(w, p["x"] + p["w"] + 2), min(h, p["y"] + p["h"] + 2)
                    crop = cv2.resize(img[y0:y1, x0:x1], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
                    cv2.imwrite(os.path.join(cd, f"{tag}{i:02d}.png"), crop)

        print(f"\n### {stem}")
        print(f"  板数 行={len(L.get('row_plates', []))} 列={len(L.get('col_plates', []))}  ok={L['ok']} offset_ok={L['offset_ok']}")
        a = L["alignment"]
        if "row_plate_width" in a:
            print(f"  行板宽 {a['row_plate_width']}   内容框右边界 {a['row_content_right']}")
        if "col_plate_height" in a:
            print(f"  列板高 {a['col_plate_height']}   内容框下边界 {a['col_content_bottom']}")
        print(f"  容量 {L['capacity']}")
        all_ok &= bool(L["ok"])
    print("\n全部通过" if all_ok else "\n有样本未通过")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
