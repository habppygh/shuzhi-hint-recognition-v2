"""
笔画掩膜（M2 唯一来源）—— 供 char_bands.py 与 m2_foreground.py 共用

约定：
  · 掩膜输入 = 一块提示板 bbox 内缩 INSET 后的 ROI（BGR，uint8）
  · 笔画 = 与底板色 BGR(90,174,206) 的最大通道差 > 阈值（"非底板即笔画"）
    亮黄填充、近黑描边、抗锯齿过渡像素**统一**由这一条覆盖，不再分两种判据（TD-16）
  · 掩膜输出 = uint8 0/1（不是 0/255），便于直接计数

M2 新增：clean_mask() 去"贴边细长条"残渣（KI-10 的 1px 假字块）。
只删「在一个轴上跨度 ≥ 半个板、另一个轴 ≤ 3px」的连通域，不按"面积小"乱删，
以免误伤真实的窄字符 `1`（宽 10~11px、高 20px）。
"""
from __future__ import annotations

import cv2
import numpy as np

from layout import PLATE_BGR

INSET = 2                 # 板 bbox 内缩，避开板自身的描边
INK_THRESHOLD = 12        # 选定阈值：8~15 是"孔洞数平台区"，12 取中位、两侧留余量（M2 实测，见 TD-20）
STRIPE_MAX_THIN = 3       # 细条在"薄"的那个轴上的最大像素
STRIPE_MIN_SPAN = 0.5     # 细条在"长"的那个轴上至少要占板内尺寸的比例
DEBRIS_MAX_AREA = 40      # 贴边碎屑的面积上限（真实单字最小约 180px，留足余量）


def plate_roi(img: np.ndarray, plate: dict, inset: int = INSET):
    """按 char_bands 的裁剪口径取一块板的 ROI，返回 (roi, x0, y0)。"""
    x0, y0 = plate["x"] + inset, plate["y"] + inset
    x1, y1 = plate["x"] + plate["w"] - inset, plate["y"] + plate["h"] - inset
    return img[y0:y1, x0:x1], x0, y0


def raw_mask(roi: np.ndarray, threshold: int = INK_THRESHOLD) -> np.ndarray:
    """非底板即笔画。"""
    diff = np.abs(roi.astype(np.int16) - PLATE_BGR).max(axis=2)
    return (diff > threshold).astype(np.uint8)


def comps(mask: np.ndarray) -> list[dict]:
    """8 连通域清单（含 1px 小块，不丢）。"""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        out.append({"label": i, "x": x, "y": y, "w": w, "h": h, "area": a})
    return out


def edge_stripes(mask: np.ndarray) -> list[dict]:
    """贴边细长条：一个轴 ≥ STRIPE_MIN_SPAN×板内尺寸，另一个轴 ≤ STRIPE_MAX_THIN。"""
    h, w = mask.shape
    out = []
    for c in comps(mask):
        horiz = c["h"] <= STRIPE_MAX_THIN and c["w"] >= STRIPE_MIN_SPAN * w
        vert = c["w"] <= STRIPE_MAX_THIN and c["h"] >= STRIPE_MIN_SPAN * h
        if horiz or vert:
            out.append({**c, "why": "h-stripe" if horiz else "v-stripe"})
    return out


def edge_debris(mask: np.ndarray) -> list[dict]:
    """贴在 ROI 最外圈、面积 < DEBRIS_MAX_AREA 的碎屑（板边框抗锯齿的边角）。

    为什么不直接"删掉所有面积 < 40 的连通域"：真实最窄字符 `1` 面积约 180px，
    但它**可能贴着 ROI 的右边界**（行板数字右对齐，实测可到 ROI 最后一列），
    所以必须加"贴边"这个前提，否则会误删真字的边缘片段。
    """
    h, w = mask.shape
    out = []
    for c in comps(mask):
        if c["area"] >= DEBRIS_MAX_AREA:
            continue
        if c["x"] <= 0 or c["y"] <= 0 or c["x"] + c["w"] >= w or c["y"] + c["h"] >= h:
            out.append({**c, "why": "border-debris"})
    return out


def clean_mask(roi: np.ndarray, threshold: int = INK_THRESHOLD, remove_stripes: bool = True):
    """返回 (mask, info)。info 记录被删掉的残渣，便于追溯，不做静默删除。"""
    m = raw_mask(roi, threshold)
    hits = []
    if remove_stripes:
        hits = edge_stripes(m) + edge_debris(m)
    for c in hits:
        m[c["y"]:c["y"] + c["h"], c["x"]:c["x"] + c["w"]] = 0
    return m, {"residue": hits, "removed_px": int(sum(c["area"] for c in hits))}


def holes(mask: np.ndarray, min_area: float = 0.0) -> int:
    """字符内部孔洞数（0/4/6/8/9 应有，孔洞突然消失说明抗锯齿被吃掉/填充粘连）。

    min_area > 0 时只数"真孔洞"（面积够大），用于把抗锯齿被打穿产生的 1~2px 针眼排除掉。
    """
    cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return 0
    n = 0
    for c, h in zip(cnts, hier[0]):
        if h[3] == -1:
            continue
        if min_area > 0 and cv2.contourArea(c) < min_area:
            continue
        n += 1
    return n


def color_classes(roi: np.ndarray, mask: np.ndarray) -> dict:
    """把掩膜像素按颜色分成 亮黄填充 / 近黑描边 / 过渡(抗锯齿) 三类，用于证明"统一处理"。"""
    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    m = mask.astype(bool)
    yellow = m & (b <= 160) & (g >= 200) & (r >= 200)
    dark = m & (b <= 90) & (g <= 90) & (r <= 90)
    trans = m & ~yellow & ~dark
    return {"ink": int(m.sum()), "yellow": int(yellow.sum()),
            "dark": int(dark.sum()), "transition": int(trans.sum())}
