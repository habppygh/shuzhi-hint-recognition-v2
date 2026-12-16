"""M3-A 任务1：字符覆盖审计。

产出：
  debug/m3/coverage.json        逐字形的完整清单（位置、真实宽高、是否模板候选）
  debug/m3/coverage_counts.png  0~9 数量柱状图（标出缺失）
  debug/m3/coverage_grid.png    0~9 真实样本拼图（每个数字一行）

纪律：
  · 只统计 S16（唯一模板来源），S07/S54 一个像素都不进。
  · 粘连块（`10`）单独计入"仅粘连"，不算作任一数字的模板样本。
  · "是否适合当模板"给出可核验的理由，不是凭感觉。
"""
import collections
import json
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import m3_common as C

DIGITS = list(range(10))
FONT = {"fontsize": 11}


def audit(stem=C.S_TEMPLATE):
    ins = C.instances(stem=stem)
    ok = [x for x in ins if not x["glued"] and not x.get("anomaly")]
    glued = [x for x in ins if x["glued"]]

    # ROI 尺寸，用于判断字符是否贴边（贴边 = 可能混入板边抗锯齿，见 KI-15）
    _, meta, _, masks = C.load(stem)
    roi_wh = {}
    for kind in ("row", "col"):
        for i in range(15):
            m, _, _, _ = masks[(kind, i)]
            roi_wh[(kind, i)] = (m.shape[1], m.shape[0])

    rows = []
    for x in ok:
        b = x["box"]
        W, H = roi_wh[(x["kind"], x["plate_index"])]
        # 只记录"是否贴 ROI 边框"，不作为不合格理由：
        # 行板 ROI 高 27~28、字形本身高 24~26，贴上下边是常态而不是被裁。
        border = (b["x0"] <= 0) or (b["y0"] <= 0) or (b["x1"] >= W - 1) or (b["y1"] >= H - 1)
        rows.append({
            "id": x["id"],
            "digit": x["digit"],
            "clue": x.get("clue"),
            "kind": x["kind"],
            "plate": x["plate_index"],
            "band": x["band"],
            "w": b["w"], "h": b["h"], "ink": b["ink"],
            "roi_w": W, "roi_h": H,
            "border_touch": bool(border),
            "aspect": round(b["w"] / float(b["h"]), 3),
        })

    cov = {}
    for d in DIGITS:
        items = [r for r in rows if r["digit"] == d]
        ws = sorted({r["w"] for r in items})
        hs = sorted({r["h"] for r in items})
        # 模板候选：独立块 + 尺寸落在本字体实测区间内（宽 10~20、高 23~27）
        good = [r for r in items if 10 <= r["w"] <= 20 and 23 <= r["h"] <= 27]
        cov[str(d)] = {
            "digit": d,
            "n": len(items),
            "n_template_candidate": len(good),
            "n_border_touch": sum(1 for r in items if r["border_touch"]),
            "w_range": [min(ws), max(ws)] if ws else None,
            "h_range": [min(hs), max(hs)] if hs else None,
            "has_independent_sample": len(items) > 0,
            "positions": ["%s%02d#%d" % ("R" if r["kind"] == "row" else "C", r["plate"], r["band"])
                          for r in items],
        }

    out = {
        "stem": stem,
        "source_image": os.path.basename(meta["source"]),
        "sha256": C.sha256(meta["source"]),
        "n_instances": len(ins),
        "n_independent_glyphs": len(rows),
        "glued_blocks": [{
            "id": g["id"], "digit": g["digit"], "w": g["box"]["w"], "h": g["box"]["h"],
            "plate": g["plate_index"], "expect_left": g["expect_left"],
            "expect_right": g["expect_right"],
        } for g in glued],
        "coverage": cov,
        "instances": rows,
        "forbidden_samples": C.S_FORBIDDEN,
        "verify_samples": C.S_VERIFY,
    }
    os.makedirs(C.DEBUG_DIR, exist_ok=True)
    with open(os.path.join(C.DEBUG_DIR, "coverage.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return out, ok, glued


def print_table(out):
    print("=" * 74)
    print("0~9 覆盖审计（唯一来源：第16关 %s）" % out["source_image"])
    print("=" * 74)
    print(f"{'数字':<4}{'独立样本':<10}{'模板候选':<10}{'贴边框':<8}{'宽':<10}{'高':<10}{'判定'}")
    for d in DIGITS:
        c = out["coverage"][str(d)]
        w = "-" if not c["w_range"] else "%d~%d" % tuple(c["w_range"])
        h = "-" if not c["h_range"] else "%d~%d" % tuple(c["h_range"])
        if c["n"] == 0:
            verdict = "缺失：无独立样本"
        elif c["n"] == 1:
            verdict = "单例：可建模板但置信必须标最低"
        elif c["n"] <= 3:
            verdict = "偏少"
        else:
            verdict = "充足"
        print(f"{d:<4}{c['n']:<10}{c['n_template_candidate']:<10}{c['n_border_touch']:<8}"
              f"{w:<10}{h:<10}{verdict}")
    for g in out["glued_blocks"]:
        print(f"  粘连块 {g['id']}: 宽 {g['w']} 高 {g['h']} -> 预期 [{g['expect_left']}, {g['expect_right']}]"
              f"（不计入任何数字的模板样本）")
    print(f"\n合计：独立字形 {out['n_independent_glyphs']} 个，粘连块 {len(out['glued_blocks'])} 个")


def fig_counts(out):
    counts = [out["coverage"][str(d)]["n"] for d in DIGITS]
    cand = [out["coverage"][str(d)]["n_template_candidate"] for d in DIGITS]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=130)
    x = np.arange(len(DIGITS))
    ax.bar(x - 0.2, counts, 0.4, label="independent samples", color="#4C78A8")
    ax.bar(x + 0.2, cand, 0.4, label="template candidates", color="#F58518")
    for i, d in enumerate(DIGITS):
        c = out["coverage"][str(d)]
        if c["n"] == 0:
            ax.text(i, 0.6, "MISSING", ha="center", va="bottom", fontsize=9, color="#D62728", rotation=90)
    ax.set_xticks(x, [str(d) for d in DIGITS])
    ax.set_xlabel("digit")
    ax.set_ylabel("count")
    ax.set_title("M3-A digit coverage (S16 only, no S07/S54)")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=.25)
    p = os.path.join(C.DEBUG_DIR, "coverage_counts.png")
    fig.tight_layout()
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_grid(out, ok, per_row=10, zoom=4):
    """每个数字一行，最多 per_row 个样本；每格左=原图灰度，右=二值掩膜。"""
    by = collections.defaultdict(list)
    for x in ok:
        by[x["digit"]].append(x)
    sub_w, sub_h = 21 * zoom, 27 * zoom
    gap_in, pad, label_w, header_h = 4, 7, 86, 36
    cell_w = sub_w * 2 + gap_in
    W = label_w + per_row * (cell_w + pad) + pad
    H = header_h + 10 * (sub_h + pad + 14) + pad
    canvas = np.full((H, W, 3), 24, np.uint8)
    cv2.putText(canvas, "S16 real glyphs per digit  (left=gray, right=binary; green=template ok, orange=side-touch)",
                (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
    for d in DIGITS:
        y0 = header_h + d * (sub_h + pad + 14)
        items = by[d][:per_row]
        cv2.putText(canvas, "digit %d  n=%d" % (d, len(by[d])), (8, y0 + sub_h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        if not items:
            cv2.putText(canvas, "NO INDEPENDENT SAMPLE", (label_w, y0 + sub_h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 230), 1, cv2.LINE_AA)
            continue
        for j, it in enumerate(items):
            g = C.crop_gray(it["stem"], it["kind"], it["plate_index"], it["box"])
            mm = C.crop_mask(it["stem"], it["kind"], it["plate_index"], it["box"])
            gg = cv2.resize(g, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
            mb = cv2.resize(mm, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
            mb = cv2.cvtColor(mb, cv2.COLOR_GRAY2BGR)
            x0 = label_w + j * (cell_w + pad)
            gh, gw = gg.shape[:2]
            mh, mw = mb.shape[:2]
            canvas[y0:y0 + min(gh, sub_h), x0:x0 + min(gw, sub_w)] = gg[:sub_h, :sub_w]
            mx = x0 + sub_w + gap_in
            canvas[y0:y0 + min(mh, sub_h), mx:mx + min(mw, sub_w)] = mb[:sub_h, :sub_w]
            col = (70, 170, 250) if it.get("side_touch") else (80, 200, 80)
            cv2.rectangle(canvas, (x0 - 1, y0 - 1), (x0 + sub_w, y0 + sub_h), col, 1)
            cv2.rectangle(canvas, (mx - 1, y0 - 1), (mx + sub_w, y0 + sub_h), col, 1)
            tag = "%s%02d#%d" % ("R" if it["kind"] == "row" else "C", it["plate_index"], it["band"])
            cv2.putText(canvas, tag, (x0, y0 + sub_h + 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (175, 175, 175), 1, cv2.LINE_AA)
    p = os.path.join(C.DEBUG_DIR, "coverage_grid.png")
    cv2.imwrite(p, canvas)
    return p


if __name__ == "__main__":
    out, ok, glued = audit()
    print_table(out)
    p1 = fig_counts(out)
    p2 = fig_grid(out, ok)
    print("\n输出：")
    print("  debug/m3/coverage.json")
    print("  " + os.path.relpath(p1, C.ROOT))
    print("  " + os.path.relpath(p2, C.ROOT))
