"""
提示块布局探测（通用，不依赖任何绝对坐标）

核心思路：先找到 15×15 棋盘，再以棋盘为唯一基准，定位上方的列提示块与左侧的行提示块。

为什么必须这样锚定（三张实测）：
    关卡  棋盘x0  格子边长  左块宽  上块高  棋盘宽
     16    114     39.2     107     160     588
     17     93     40.6      86     159     609
     18    114     39.2     108     130     588
  棋盘右边界恒为 701，而「左块宽 + 棋盘宽 = 695」保持不变 ——
  也就是说左块随该关最长行提示位数变宽变窄时，是棋盘在吸收这部分空间，
  棋盘自身的宽度、格子边长、左边位置都会变。所以：
    · 绝对坐标必失效；
    · 唯一稳定的东西是「提示块相对棋盘的偏移」。

实测稳定的相对偏移（三张图残差都在 0~1px）：
    行提示块右边界 = 棋盘.x0 - 5
    行提示块上边界 = 棋盘.y0 + 5
    行提示块行距   = 棋盘格子高
    列提示块左边界 = 棋盘.x0 + 2
    列提示块下边界 = 棋盘.y0 - 3
    列提示块列距   = 棋盘格子宽
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

PLATE_BGR = np.array([90, 174, 206], np.int16)   # 提示板填充（三个关卡一致，纯色）
CELL_BGR = np.array([222, 239, 238], np.int16)   # 棋盘空格填充
PLATE_TOL = 20
CELL_TOL = 12
MIN_PLATE_AREA = 300
MIN_BOARD_AREA = 20000

OFF_ROW_GAP = 5        # 行块右边界到棋盘左边界
OFF_ROW_TOP = 5        # 行块上边界到棋盘上边界
OFF_COL_GAP = 2        # 列块左边界到棋盘左边界
OFF_COL_BOTTOM = 3     # 列块下边界到棋盘上边界

TOL_POS = 4            # 相对偏移允许残差
TOL_BOARD = 6          # 棋盘「格色实测」与「提示块反推」允许的分歧


def color_mask(img: np.ndarray, bgr: np.ndarray, tol: int) -> np.ndarray:
    d = np.abs(img.astype(np.int16) - bgr).max(axis=2)
    return ((d <= tol).astype(np.uint8)) * 255


def components(mask: np.ndarray, min_area: int) -> list[dict]:
    n, _, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < min_area:
            continue
        out.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h), "area": int(a)})
    return out


def imread_unicode(path: str):
    """cv2.imread 在 Windows 上遇到中文路径会静默失败，这里用 numpy 读字节再解码。"""
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def detect_board(img: np.ndarray) -> dict | None:
    """棋盘空格填充色 → 闭运算跨过 2px 网格线 → 取最大连通域。"""
    m = color_mask(img, CELL_BGR, CELL_TOL)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    comps = components(m, MIN_BOARD_AREA)
    if not comps:
        return None
    b = max(comps, key=lambda c: c["area"])
    b["x1"] = b["x"] + b["w"] - 1
    b["y1"] = b["y"] + b["h"] - 1
    b["source"] = "cell-color"
    return b


def _board_from_cols(plates: list[dict]) -> dict | None:
    """
    棋盘检测失败时的兜底：从底板自身反推棋盘。
    做法：按「底边 y」聚类，取成员最多的那一簇当列提示块（列板底边必然齐平），
    再由列块反推棋盘左上角与格子边长。
    """
    if not plates:
        return None
    # 按底边聚类，容差用 TOL_POS。早前用「除以 3 分桶」，同一关的列板底边如果出现
    # 501 和 504 两种值就会裂成两簇（实测 MuMu-20261205-151436-982 裂成 11+4），
    # 选中 11 个那簇后反推出的棋盘左边界会从 114 错到 271。见 TECHNICAL_DECISIONS TD-17。
    ordered = sorted(plates, key=lambda c: c["y"] + c["h"] - 1)
    clusters: list[list[dict]] = [[ordered[0]]]
    for c in ordered[1:]:
        if (c["y"] + c["h"] - 1) - (clusters[-1][-1]["y"] + clusters[-1][-1]["h"] - 1) <= TOL_POS:
            clusters[-1].append(c)
        else:
            clusters.append([c])
    best = max(clusters, key=lambda g: (len(g), max(x["x"] for x in g) - min(x["x"] for x in g)))
    if len(best) < 10:
        return None
    xs = sorted(c["x"] for c in best)
    pitch = float(np.median(np.diff(xs))) if len(xs) > 1 else 39.2
    x0 = min(xs) - OFF_COL_GAP
    y0 = int(round(np.median([c["y"] + c["h"] - 1 for c in best]))) + OFF_COL_BOTTOM
    w = int(round(pitch * 15))
    return {"x": int(x0), "y": int(y0), "w": w, "h": w, "x1": int(x0 + w - 1),
            "y1": int(y0 + w - 1), "area": w * w, "source": "derived-from-plates"}


def classify(comps: list[dict], board: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """
    用「相对棋盘的位置」分类，形状只作合法性佐证、不作硬门槛。

    为什么不用形状当门槛：如果某关最长列提示只有 1 位数字，列板会变成约 31×40 的方块，
    长宽比不足 1.5，用形状筛选会直接漏检。而「在棋盘上方 / 在棋盘左侧」这两个区域
    天然互斥，位置判据在任何位数组合下都成立。
    """
    bx0, by0, bx1, by1 = board["x"], board["y"], board["x1"], board["y1"]
    cols, rows, rejected = [], [], []
    for c in comps:
        cx1, cy1 = c["x"] + c["w"] - 1, c["y"] + c["h"] - 1
        above = cy1 <= by0 + 2 and c["x"] >= bx0 - 10 and cx1 <= bx1 + 10
        left = cx1 <= bx0 - 1 and c["y"] >= by0 - 14 and cy1 <= by1 + 14
        if above and not left:
            c["aspect"] = round(c["h"] / c["w"], 3)
            cols.append(c)
        elif left and not above:
            c["aspect"] = round(c["h"] / c["w"], 3)
            rows.append(c)
        else:
            why = "both-regions" if (above and left) else (
                "neither-region(above=%s,left=%s)" % (above, left))
            rejected.append({**c, "why": why})
    cols.sort(key=lambda c: c["x"])
    rows.sort(key=lambda c: c["y"])

    # 位置判据之外只留一条极弱的合理性检查，防止把 8×8 的噪点当板子
    cols = [c for c in cols if c["h"] >= 18 and c["w"] >= 14]
    rows = [c for c in rows if c["w"] >= 18 and c["h"] >= 14]
    return cols, rows, rejected


def union_bbox(items: list[dict]) -> dict | None:
    if not items:
        return None
    x0 = min(i["x"] for i in items)
    y0 = min(i["y"] for i in items)
    x1 = max(i["x"] + i["w"] - 1 for i in items)
    y1 = max(i["y"] + i["h"] - 1 for i in items)
    return {"x": x0, "y": y0, "w": x1 - x0 + 1, "h": y1 - y0 + 1, "x1": x1, "y1": y1}


def plausible_board(b: dict | None, w: int, h: int) -> bool:
    """
    棋盘候选的合理性过滤（全部用相对量，不用绝对坐标）：
      · 必须完整落在画面内；
      · 必须近似正方（棋盘是 15×15）；
      · 必须是画面里的主导方块（边长 ≥ 画面短边的 0.5 倍）。
    目的只有一个：把「棋盘已被填充时退化出来的小块」挡掉，宁可报失败也不输出错的框。
    """
    if not b:
        return False
    if b["x"] < 0 or b["y"] < 0 or b["x1"] > w - 1 or b["y1"] > h - 1:
        return False
    if abs(b["w"] - b["h"]) > max(8, 0.04 * b["h"]):
        return False
    if b["w"] < 0.5 * min(w, h):
        return False
    return True


def detect_layout(img: np.ndarray, force_fallback: bool = False) -> dict:
    h, w = img.shape[:2]
    plate_c = components(cv2.morphologyEx(color_mask(img, PLATE_BGR, PLATE_TOL),
                                          cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)),
                         MIN_PLATE_AREA)

    # 棋盘候选：格色实测最准，但会被「已填充的格子」破坏；提示块反推虽粗糙，
    # 只要有 15 块板对齐就永远算得出来。两条路都试，用「能否切出 15+15」当裁判。
    cands = []
    if not force_fallback:
        b = detect_board(img)
        if plausible_board(b, w, h):
            cands.append(b)
    b2 = _board_from_cols(plate_c)
    if plausible_board(b2, w, h) and all(
            abs(b2["x"] - c["x"]) > 2 or abs(b2["y"] - c["y"]) > 2 for c in cands):
        cands.append(b2)
    if not cands:
        return {"ok": False, "error": "board-not-plausible",
                "note": "棋盘太小/不成方形/超出画面，通常意味着截到的不是刚进关卡的空棋盘",
                "image_size": [w, h],
                "rejected": [{**c, "why": "no-valid-board"} for c in plate_c],
                "col_plates": [], "row_plates": []}

    trials = []
    for c in cands:
        _cols, _rows, _rej = classify(plate_c, c)
        trials.append((c, _cols, _rows, _rej))
    good = [t for t in trials if len(t[1]) == 15 and len(t[2]) == 15]
    board, cols, rows, rejected = good[0] if good else max(
        trials, key=lambda t: len(t[1]) + len(t[2]))
    board_conflict = len(cands) > 1 and not good

    cols, rows, rejected = classify(plate_c, board)
    cell_w = board["w"] / 15.0
    cell_h = board["h"] / 15.0

    col_block = union_bbox(cols)
    row_block = union_bbox(rows)

    checks = {}
    if col_block:
        checks["col_left_minus_board_x0"] = col_block["x"] - board["x"]
        checks["col_bottom_to_board_top"] = board["y"] - col_block["y1"]
    if row_block:
        checks["row_right_to_board_x0"] = board["x"] - row_block["x1"]
        checks["row_top_minus_board_y0"] = row_block["y"] - board["y"]

    ok_pos = True
    if col_block:
        ok_pos &= abs(checks["col_left_minus_board_x0"] - OFF_COL_GAP) <= TOL_POS
        ok_pos &= abs(checks["col_bottom_to_board_top"] - OFF_COL_BOTTOM) <= TOL_POS
    if row_block:
        ok_pos &= abs(checks["row_right_to_board_x0"] - OFF_ROW_GAP) <= TOL_POS
        ok_pos &= abs(checks["row_top_minus_board_y0"] - OFF_ROW_TOP) <= TOL_POS

    # 该关的「最大位数容量」：由块尺寸推断，供阶段二裁剪时判断够不够高/够不够宽
    cap_col = int(round((col_block["h"] - 10) / 30)) if col_block else 0
    cap_row = int(round((row_block["w"] - 8) / 20)) if row_block else 0

    return {
        "ok": len(cols) == 15 and len(rows) == 15 and ok_pos,
        "board_conflict": board_conflict,
        "board_candidates": [
            {"x": t[0]["x"], "y": t[0]["y"], "w": t[0]["w"], "h": t[0]["h"],
             "source": t[0]["source"], "plates": f"{len(t[1])}+{len(t[2])}"}
            for t in trials
        ],
        "image_size": [w, h],
        "board": board,
        "cell": {"w": cell_w, "h": cell_h},
        "col_block": col_block,
        "row_block": row_block,
        "col_plates": cols,
        "row_plates": rows,
        "rejected": rejected,
        "checks": checks,
        "offset_ok": bool(ok_pos),
        "capacity": {"col_lines": cap_col, "row_digits": cap_row},
    }


# ---------------------------------------------------------------- 可视化与批处理

def draw(img: np.ndarray, L: dict) -> np.ndarray:
    vis = img.copy()
    b = L.get("board")
    if b:
        cv2.rectangle(vis, (b["x"], b["y"]), (b["x1"], b["y1"]), (0, 200, 0), 2)
        for i in range(16):
            gx = int(round(b["x"] + i * L["cell"]["w"]))
            gy = int(round(b["y"] + i * L["cell"]["h"]))
            if b["x"] <= gx <= b["x1"]:
                cv2.line(vis, (gx, b["y"]), (gx, b["y"] + 8), (0, 200, 0), 1)
            if b["y"] <= gy <= b["y1"]:
                cv2.line(vis, (b["x"], gy), (b["x"] + 8, gy), (0, 200, 0), 1)
    cb, rb = L.get("col_block"), L.get("row_block")
    if cb:
        cv2.rectangle(vis, (cb["x"], cb["y"]), (cb["x1"], cb["y1"]), (0, 215, 255), 2)
    if rb:
        cv2.rectangle(vis, (rb["x"], rb["y"]), (rb["x1"], rb["y1"]), (255, 128, 0), 2)
    for i, c in enumerate(L.get("col_plates", [])):
        cv2.rectangle(vis, (c["x"], c["y"]), (c["x"] + c["w"] - 1, c["y"] + c["h"] - 1), (0, 255, 0), 1)
        cv2.putText(vis, str(i), (c["x"] + 1, c["y"] + c["h"] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1)
    for i, c in enumerate(L.get("row_plates", [])):
        cv2.rectangle(vis, (c["x"], c["y"]), (c["x"] + c["w"] - 1, c["y"] + c["h"] - 1), (0, 255, 0), 1)
        cv2.putText(vis, str(i), (c["x"] + 1, c["y"] + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 255), 1)

    # 底部加信息条（不覆盖原图内容）
    band = np.zeros((86, vis.shape[1], 3), np.uint8)
    band[:] = (24, 24, 24)
    cap = L.get("capacity", {"col_lines": 0, "row_digits": 0})
    lines = [
        f"board x0={b['x']} y0={b['y']} x1={b['x1']} y1={b['y1']}  cell={L['cell']['w']:.1f}x{L['cell']['h']:.1f}  src={b['source']}" if b else f"board=None  {L.get('error', '')}",
        f"col_block {cb['x']},{cb['y']}-{cb['x1']},{cb['y1']} ({cb['w']}x{cb['h']})" if cb else "col_block=None",
        f"row_block {rb['x']},{rb['y']}-{rb['x1']},{rb['y1']} ({rb['w']}x{rb['h']})" if rb else "row_block=None",
        f"plates {len(L.get('col_plates', []))}+{len(L.get('row_plates', []))}  capacity col_lines={cap['col_lines']} row_digits={cap['row_digits']}  ok={L['ok']}",
    ]
    for i, t in enumerate(lines):
        cv2.putText(band, t, (6, 19 + i * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([vis, band])


def main() -> int:
    root = r"D:\shuzhi"
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force_fallback = "--fallback" in sys.argv
    srcs = args or [
        os.path.join(root, "MuMu-20261211-035706-099.png"),
        os.path.join(root, "new photo", "MuMu-20261211-230729-516.png"),
        os.path.join(root, "new photo", "MuMu-20261211-231556-517.png"),
    ]
    out_root = os.path.join(root, "out", "visualizations", "layout")
    if force_fallback:
        print("*** 强制走兜底路径（不检测棋盘格，由提示块反推）***")
    os.makedirs(out_root, exist_ok=True)
    summary = []
    for p in srcs:
        img = imread_unicode(p)
        if img is None:
            print("读取失败:", p)
            continue
        stem = os.path.splitext(os.path.basename(p))[0]
        L = detect_layout(img, force_fallback=force_fallback)
        d = os.path.join(out_root, stem + ("_fallback" if force_fallback else ""))
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, "layout_overlay.png"), draw(img, L))
        with open(os.path.join(d, "layout.json"), "w", encoding="utf-8") as f:
            json.dump({"source": p, **L}, f, ensure_ascii=False, indent=2)
        summary.append((stem, L))
        print(f"\n### {stem}")
        if "board" in L:
            b = L["board"]
            print(f"  棋盘      ({b['x']},{b['y']})-({b['x1']},{b['y1']})  {b['w']}x{b['h']}  格子 {L['cell']['w']:.2f}x{L['cell']['h']:.2f}  [{b['source']}]")
        if L.get("col_block"):
            c = L["col_block"]
            print(f"  列提示块  ({c['x']},{c['y']})-({c['x1']},{c['y1']})  {c['w']}x{c['h']}  板数={len(L['col_plates'])}")
        if L.get("row_block"):
            r = L["row_block"]
            print(f"  行提示块  ({r['x']},{r['y']})-({r['x1']},{r['y1']})  {r['w']}x{r['h']}  板数={len(L['row_plates'])}")
        print(f"  相对偏移  {L.get('checks')}")
        if L.get("capacity"):
            print(f"  容量推断  列可容纳行数={L['capacity']['col_lines']}  行可容纳位数={L['capacity']['row_digits']}")
        if not L.get("ok"):
            print(f"  失败原因  {L.get('error') or '计数/偏移未通过'}  {L.get('note', '')}")
        print(f"  被排除 {len(L.get('rejected', []))} 项: {[r['why'] for r in L.get('rejected', [])]}")
        print(f"  判定 ok={L['ok']}")
    with open(os.path.join(out_root, "layout_summary.json"), "w", encoding="utf-8") as f:
        json.dump([{"stem": s, **{k: v for k, v in L.items() if k != "rejected"}} for s, L in summary],
                  f, ensure_ascii=False, indent=2)
    print("\n输出目录:", out_root)
    return 0 if all(L["ok"] for _, L in summary) else 1


if __name__ == "__main__":
    raise SystemExit(main())
