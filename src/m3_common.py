"""M3-A 公共层：人工标注表、字符实例枚举、真实 bbox 测量。

设计约束（来自用户 M3-A 指令）：
  · 标注来源只认 SAMPLE_INVENTORY.md §3（人工看图标注，唯一 ground truth）。
  · 模板只允许 S16；S17/S18 留给后续跨关验证；S07/S54 严禁进入模板库。
  · 本模块不做任何识别，只做"标注 -> 字符实例"的映射和几何测量。

注意：char_bands.json 里的 cross0/cross1 实测恒为 0..w-1（等轴重复），不是垂直跨度，
所以字符真实宽高在这里从 clean_mask 重新测量，不采信 cross 字段。
"""
import hashlib
import json
import os

import numpy as np

import inkmask
from layout import imread_unicode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "out", "visualizations")
DEBUG_DIR = os.path.join(ROOT, "debug", "m3")
TPL_DIR = os.path.join(ROOT, "templates", "digits")

# 模板唯一合法来源
S_TEMPLATE = "MuMu-20261211-035706-099"      # S16 第16关
# 跨关验证样本（M3-C 才用，本阶段只登记不取样）
S_VERIFY = ["MuMu-20261211-230729-516", "MuMu-20261211-231556-517"]
# 严禁进入模板库
S_FORBIDDEN = ["MuMu-20261205-151436-982", "MuMu-20261204-012608-784"]

# ---- 人工标注（SAMPLE_INVENTORY.md §3）----
# 行：左->右 的顺序，与图中字符顺序一致
ANN_ROWS = [
    [2, 4, 2],
    [3, 3, 3],
    [1, 2, 3],
    [2, 2, 2, 1, 3],
    [2, 1],
    [1],
    [4, 4, 2],
    [1, 4, 3, 1],
    [10, 1],
    [8],
    [1, 7],
    [4],
    [4, 3, 3],
    [5, 1],
    [11],
]
# 列：底（贴棋盘）->上 的顺序，与图中"自下而上"一致
ANN_COLS = [
    [1, 1],
    [4, 1, 2],
    [4, 1, 4],
    [4, 3, 1],
    [3, 4, 2, 1],
    [2, 5, 2, 1],
    [1, 1, 4, 1, 1],
    [1, 1, 3, 3, 1],
    [1, 1, 3, 1, 3],
    [2, 5, 3],
    [1, 1, 6, 1, 2],
    [1, 1, 5],
    [1, 1, 1, 1, 1],
    [2, 1, 1],
    [1, 1, 2, 1],
]

_cache = {}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def load(stem):
    """返回 (img, meta, bands_json, masks)，结果缓存。"""
    if stem in _cache:
        return _cache[stem]
    meta_path = os.path.join(OUT_DIR, stem, "roi.json")
    bands_path = os.path.join(OUT_DIR, stem, "char_bands.json")
    meta = json.load(open(meta_path, encoding="utf-8"))
    bands = json.load(open(bands_path, encoding="utf-8"))
    img = imread_unicode(meta["source"])
    if img is None:
        raise RuntimeError("读图失败: %s" % meta["source"])
    masks = {}
    for key, kind in (("row_plates", "row"), ("col_plates", "col")):
        for i, p in enumerate(meta[key]):
            roi, ox, oy = inkmask.plate_roi(img, p)
            m, info = inkmask.clean_mask(roi)
            masks[(kind, i)] = (m, ox, oy, info)
    _cache[stem] = (img, meta, bands, masks)
    return _cache[stem]


def _bbox_in_slice(sub):
    """sub: 已切出的 2D 布尔/uint8 掩膜，返回 (x0,x1,y0,y1) 或 None。"""
    ys, xs = np.where(sub > 0)
    if len(ys) == 0:
        return None
    return int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())


def char_boxes(stem, kind, plate_index):
    """返回该板每个字块的真实墨迹 bbox（ROI 坐标系）。

    行板沿 x 切、列板沿 y 切；bbox 的两轴都在切出的子图内再收紧一次，
    因此得到的是"真实笔画外接框"，不含板边空白。

    注意：char_bands.json 里的 a0/a1 是**原图绝对坐标**（与 content 同帧），
    这里必须减去 ROI 偏移后再切 ROI 掩膜，否则列板会全部切空。
    """
    img, meta, bands, masks = load(stem)
    m, ox, oy, info = masks[(kind, plate_index)]
    key = "row_plates" if kind == "row" else "col_plates"
    off = ox if kind == "row" else oy
    out = []
    for k, b in enumerate(bands[key][plate_index]["bands"]):
        a0, a1 = int(b["a0"]) - off, int(b["a1"]) - off
        if kind == "row":
            sub = m[:, a0:a1 + 1]
        else:
            sub = m[a0:a1 + 1, :]
        bb = _bbox_in_slice(sub)
        if bb is None:
            out.append(None)
            continue
        sx0, sx1, sy0, sy1 = bb
        if kind == "row":
            x0, x1, y0, y1 = a0 + sx0, a0 + sx1, sy0, sy1
        else:
            x0, x1, y0, y1 = sx0, sx1, a0 + sy0, a0 + sy1
        out.append({
            "band": k,
            "x0": x0, "x1": x1, "y0": y0, "y1": y1,
            "w": x1 - x0 + 1, "h": y1 - y0 + 1,
            "ink": int((m[y0:y1 + 1, x0:x1 + 1] > 0).sum()),
        })
    return out


def plate_labels(kind, plate_index):
    """该板的标注数字序列，按"字块顺序"返回。

    行板：字块顺序 = 左->右 = 标注顺序。
    列板：字块顺序 = 上->下，而标注是底->上，故需要反转。
    """
    ann = ANN_ROWS[plate_index] if kind == "row" else list(reversed(ANN_COLS[plate_index]))
    return ann


def plate_glyphs(kind, plate_index):
    """把标注展开成"字形序列"，按字块顺序（行：左->右；列：下->上）。

    `10` 展开成两个字形 [1, 0]，`11` 展开成 [1, 1]。
    返回 [(clue, glyph_digit, idx_in_clue), ...]
    """
    ann = ANN_ROWS[plate_index] if kind == "row" else list(reversed(ANN_COLS[plate_index]))
    out = []
    for clue in ann:
        s = str(clue)
        for j, ch in enumerate(s):
            out.append((clue, int(ch), j))
    return out


def instances(stem=S_TEMPLATE, kinds=("row", "col")):
    """枚举全部字形实例。

    三种情形分开处理，绝不硬凑：
      · 字块数 == 字形数：一一对应，全部可独立成模板候选；
      · 字块数 == 字形数 - 1：恰有一处"两个字形粘成一块"（第16关就是 R09 的 `10`），
        该块单独标 glued=True，digit 记成字符串，不当作单个数字模板；
      · 其它情况：整块板标 anomaly=True，如实记录，不猜。
    """
    img, meta, bands, masks = load(stem)
    res = []
    for kind in kinds:
        key = "row_plates" if kind == "row" else "col_plates"
        for i in range(15):
            boxes = char_boxes(stem, kind, i)
            glyphs = plate_glyphs(kind, i)
            tag = "R" if kind == "row" else "C"
            if len(boxes) == len(glyphs):
                for k, (g, box) in enumerate(zip(glyphs, boxes)):
                    if box is None:
                        res.append({"id": "%s_%s%02d_%d" % (stem[-13:], tag, i, k), "stem": stem,
                                    "kind": kind, "plate_index": i, "band": k,
                                    "digit": g[1], "glued": False, "empty": True})
                        continue
                    res.append({
                        "id": "%s_%s%02d_%d" % (stem[-13:], tag, i, k),
                        "stem": stem, "kind": kind, "plate_index": i, "band": k,
                        "digit": g[1], "clue": g[0], "idx_in_clue": g[2],
                        "glued": False, "box": box,
                    })
                continue
            if len(boxes) == len(glyphs) - 1:
                # 找出那个两位数字 clue 在字形序列里的位置
                pair_at = [k for k, g in enumerate(glyphs) if len(str(g[0])) == 2 and g[2] == 0]
                if len(pair_at) == 1:
                    p = pair_at[0]
                    for k, box in enumerate(boxes):
                        if box is None:
                            continue
                        if k == p:
                            res.append({
                                "id": "%s_%s%02d_%d" % (stem[-13:], tag, i, k),
                                "stem": stem, "kind": kind, "plate_index": i, "band": k,
                                "digit": str(glyphs[p][0]), "clue": glyphs[p][0],
                                "idx_in_clue": 0, "glued": True, "box": box,
                                "expect_left": glyphs[p][1], "expect_right": glyphs[p + 1][1],
                            })
                        else:
                            gi = k if k < p else k + 1
                            g = glyphs[gi]
                            res.append({
                                "id": "%s_%s%02d_%d" % (stem[-13:], tag, i, k),
                                "stem": stem, "kind": kind, "plate_index": i, "band": k,
                                "digit": g[1], "clue": g[0], "idx_in_clue": g[2],
                                "glued": False, "box": box,
                            })
                    continue
                # 对不上就整板标异常
            res.append({
                "id": "%s_%s%02d_ANOMALY" % (stem[-13:], tag, i),
                "stem": stem, "kind": kind, "plate_index": i,
                "digit": None, "glued": False, "anomaly": True,
                "n_bands": len(boxes), "n_glyphs": len(glyphs),
                "labels": [g[0] for g in glyphs], "boxes": boxes,
            })
    return res


def crop_gray(stem, kind, plate_index, box):
    """按真实 bbox 从原图裁灰度（BGR）小图。"""
    img, meta, bands, masks = load(stem)
    m, ox, oy, info = masks[(kind, plate_index)]
    x0 = ox + box["x0"]
    x1 = ox + box["x1"]
    y0 = oy + box["y0"]
    y1 = oy + box["y1"]
    return img[y0:y1 + 1, x0:x1 + 1].copy()


def crop_mask(stem, kind, plate_index, box):
    img, meta, bands, masks = load(stem)
    m, ox, oy, info = masks[(kind, plate_index)]
    return (m[box["y0"]:box["y1"] + 1, box["x0"]:box["x1"] + 1] > 0).astype(np.uint8) * 255


def img_xy(stem, kind, plate_index, box):
    """返回该字符在原图中的绝对框 (x, y, w, h)。"""
    img, meta, bands, masks = load(stem)
    m, ox, oy, info = masks[(kind, plate_index)]
    return ox + box["x0"], oy + box["y0"], box["w"], box["h"]
