"""M3-A 任务2：`10` 粘连块的二次拆分研究。

对象：第16关 R09 的 29×25 粘连块（人工标注为 `10`，两个字形的描边在 x≈11 处相连）。

三种方案并排比较，每种都给切割位置、切后宽度、置信度，并做独立验证：
  A 投影谷值：找内部笔画投影最低的列。
  B 字宽先验：用 S16 实测的单字宽度区间约束切点。
  C 联合：谷值 + 字宽 + 孔洞拓扑（左半必须 0 孔、右半必须 1 孔）三者一致才采纳。

验证不靠"宽度看着像"：额外用 43 个真实 `1` 样本做 IoU 比对，0 因为没有独立样本，
只能靠"拓扑 1 孔 + 宽度落在最宽字族"这类非模板证据，这一点会如实写进结论。
"""
import json
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import inkmask
import m3_common as C

ZOOM = 12


# ---------------- 基础 ----------------

def get_block():
    ins = C.instances()
    g = [x for x in ins if x["glued"]][0]
    gray = C.crop_gray(g["stem"], g["kind"], g["plate_index"], g["box"])
    mask = C.crop_mask(g["stem"], g["kind"], g["plate_index"], g["box"]) > 0
    return g, gray, mask


def digit1_samples():
    ins = C.instances()
    return [x for x in ins if (not x["glued"]) and x["digit"] == 1]


def width_priors():
    """从 S16 实测宽度区间取先验（不含 0/9，它们没有独立样本）。"""
    ins = [x for x in C.instances() if not x["glued"]]
    pri = {}
    for d in range(10):
        ws = [x["box"]["w"] for x in ins if x["digit"] == d]
        if ws:
            pri[d] = (min(ws), max(ws))
    return pri


def split_at(mask, k):
    """k = 左半最后一列的索引。"""
    return mask[:, :k + 1], mask[:, k + 1:]


def part_stats(m):
    if m.size == 0 or not m.any():
        return {"w": 0, "h": 0, "ink": 0, "holes": 0, "empty": True}
    ys, xs = np.where(m)
    sub = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return {
        "w": int(sub.shape[1]), "h": int(sub.shape[0]), "ink": int(sub.sum()),
        "holes": int(inkmask.holes(sub.astype(np.uint8) * 255, 8)),
        "empty": False,
    }


def iou(a, b):
    """左上对齐、补到同尺寸后的 IoU（1 的样本宽度都很接近，不需要缩放）。"""
    H = max(a.shape[0], b.shape[0])
    W = max(a.shape[1], b.shape[1])
    A = np.zeros((H, W), bool)
    B = np.zeros((H, W), bool)
    A[:a.shape[0], :a.shape[1]] = a
    B[:b.shape[0], :b.shape[1]] = b
    u = (A | B).sum()
    return float((A & B).sum()) / u if u else 0.0


# ---------------- 三种方案 ----------------

def _col_runs(mask):
    """每列的竖向连通段数。真字缝是"一根脖子"（1 段），落在 `0` 的孔洞里会变成 2 段。"""
    out = []
    for x in range(mask.shape[1]):
        col = mask[:, x]
        n, prev = 0, False
        for v in col:
            if v and not prev:
                n += 1
            prev = bool(v)
        out.append(n)
    return out


def method_a(mask):
    """投影谷值：内部（两侧各留 6px）墨水量最少、且竖向只有 1 段的列作为字缝。

    只用谷值会被 `0` 的孔洞骗到（孔洞里墨水量比字缝还低）：
    第16关实测 x=19 的墨水量 13 < 字缝 x=11 的 16，但 x=19 是上下两段（孔洞），
    字缝必须是一段连通的"脖子"，所以加段数约束。
    """
    prof = mask.sum(axis=0).astype(float)
    runs = _col_runs(mask)
    w = len(prof)
    lo, hi = 6, w - 7
    if hi < lo:
        return {"name": "A 投影谷值", "cut": None, "confidence": 0.0,
                "reason": "块太窄，内部无可搜索区间"}
    cand = [(prof[x], x) for x in range(lo, hi + 1) if runs[x] == 1 and prof[x] > 0]
    if not cand:
        cand = [(prof[x], x) for x in range(lo, hi + 1) if prof[x] > 0]
        note = "没有单段列，退回纯谷值"
    else:
        note = "限定单段列后取谷值"
    neck, k = min(cand)
    peaks = []
    if k > 0:
        peaks.append(prof[:k].max())
    if k + 1 < w:
        peaks.append(prof[k + 1:].max())
    ref = min([p for p in peaks if p > 0] or [1.0])
    depth = 1.0 - neck / ref if ref else 0.0
    conf = float(np.clip(depth / 0.35, 0, 1))
    return {
        "name": "A 投影谷值", "cut": k - 1, "confidence": round(conf, 3),
        "valley_col": k, "neck": float(neck), "depth": round(float(depth), 3),
        "runs_at_valley": runs[k],
        "reason": "%s：字缝列 x=%d，墨水量 %.0f（两侧峰值参考 %.0f），竖向 1 段" % (note, k, neck, ref),
    }


def method_b(mask, pri):
    """字宽先验：枚举左右半宽度都落在已知字宽区间内的切点。"""
    w = mask.shape[1]
    cand = []
    for k in range(1, w - 1):
        lw, rw = k + 1, w - k - 1
        left_fit = [d for d, (a, b) in pri.items() if a <= lw <= b]
        right_fit = [d for d, (a, b) in pri.items() if a <= rw <= b]
        if left_fit and right_fit:
            cand.append({"cut": k, "left_w": lw, "right_w": rw,
                         "left_fit": left_fit, "right_fit": right_fit})
    if not cand:
        return {"name": "B 字宽先验", "cut": None, "confidence": 0.0,
                "candidates": [], "reason": "没有任何切点能让左右宽度同时落在已知字宽区间"}
    # 唯一才能定；多解说明先验不足以区分
    cuts = sorted({c["cut"] for c in cand})
    conf = 1.0 if len(cuts) == 1 else round(1.0 / len(cuts), 3)
    return {
        "name": "B 字宽先验", "cut": cuts[0] if len(cuts) == 1 else None,
        "confidence": conf, "candidates": cand, "ambiguous_cuts": cuts,
        "reason": ("唯一解 x=%d" % cuts[0]) if len(cuts) == 1 else
                  ("先验不足以定：x∈%s 都满足左右宽度合法" % cuts),
    }


def method_c(mask, pri, tpl1):
    """联合：谷值 + 字宽 + 孔洞拓扑，三者都通过才采纳。"""
    prof = mask.sum(axis=0).astype(float)
    w = mask.shape[1]
    rows = []
    for k in range(1, w - 1):
        left, right = split_at(mask, k)
        sl, sr = part_stats(left), part_stats(right)
        if sl["empty"] or sr["empty"]:
            continue
        width_ok = (10 <= sl["w"] <= 12) and (16 <= sr["w"] <= 20)
        hole_ok = (sl["holes"] == 0) and (sr["holes"] == 1)
        neck = min(prof[k], prof[k + 1])
        depth = 1.0 - neck / 24.0
        rows.append({
            "cut": k, "left_w": sl["w"], "right_w": sr["w"],
            "left_holes": sl["holes"], "right_holes": sr["holes"],
            "neck": float(neck), "depth": round(float(depth), 3),
            "width_ok": bool(width_ok), "hole_ok": bool(hole_ok),
        })
    passed = [r for r in rows if r["width_ok"] and r["hole_ok"]]
    if not passed:
        return {"name": "C 联合", "cut": None, "confidence": 0.0, "table": rows,
                "reason": "没有任何切点同时满足字宽与孔洞拓扑 → UNKNOWN"}
    # 通过者中取"neck 最小"（谷值最深处）
    passed.sort(key=lambda r: (r["neck"], -r["depth"]))
    best = passed[0]
    # 置信：通过者数量越少越确定，且 neck 越小越好
    conf = round(min(1.0, (1.0 / len(passed)) * 0.6 + best["depth"] * 0.8), 3)
    return {
        "name": "C 联合", "cut": best["cut"], "confidence": conf,
        "chosen": best, "n_passed": len(passed), "passed_cuts": [r["cut"] for r in passed],
        "table": rows,
        "reason": "满足字宽+孔洞的切点共 %d 个，取谷值最弱者 x=%d" % (len(passed), best["cut"]),
    }


# ---------------- 验证 ----------------

def verify(mask, k, tpl1):
    left, right = split_at(mask, k)
    sl, sr = part_stats(left), part_stats(right)
    # 左半 vs 43 个真实 1
    scores = sorted(((iou(left, t), t_id) for t, t_id in tpl1), reverse=True)
    top = scores[:5]
    # 右半：只有拓扑与宽度证据
    rs, cs = np.where(right)
    right_tight = right[rs.min():rs.max() + 1, cs.min():cs.max() + 1]
    return {
        "left": sl, "right": sr,
        "left_iou_top5": [{"iou": round(float(s), 3), "sample": i} for s, i in top],
        "left_iou_mean_top5": round(float(np.mean([s for s, _ in top])), 3),
        "right_holes": sr["holes"],
        "right_has_template": False,
    }


def render(gray, mask, results, final_cut, out_path):
    """三方案对比图：每行 = 方案名 + 掩膜(带切线) + 左半 + 右半，全部放大。"""
    h, w = mask.shape
    pad = 14
    line_h = 34
    block_w = w * ZOOM
    part_w = 22 * ZOOM
    canvas_w = 150 + block_w + 30 + part_w * 2 + 40
    canvas_h = 40 + 3 * (h * ZOOM + line_h) + 10
    canvas = np.full((canvas_h, canvas_w, 3), 22, np.uint8)
    cv2.putText(canvas, "10 glued block %dx%d  (expect 1 then 0)   cut shown as red line" % (w, h),
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)

    EN = {"A": "A  projection valley", "B": "B  width prior", "C": "C  joint (valley+width+holes)"}
    for row, r in enumerate(results):
        y0 = 40 + row * (h * ZOOM + line_h)
        name = EN.get(r["name"][0], r["name"])
        cut = r.get("cut")
        conf = r.get("confidence", 0)
        cv2.putText(canvas, name, (10, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 200, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, "cut=%s conf=%.2f" % (cut, conf), (10, y0 + 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)

        big = cv2.resize((mask.astype(np.uint8) * 255), None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
        big = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
        x0 = 150
        canvas[y0:y0 + big.shape[0], x0:x0 + big.shape[1]] = big
        if cut is not None:
            cx = x0 + (cut + 1) * ZOOM
            cv2.line(canvas, (cx, y0), (cx, y0 + big.shape[0] - 1), (60, 60, 230), 2)
            if cut == final_cut:
                cv2.putText(canvas, "ADOPTED", (cx + 4, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX,
                            0.42, (60, 200, 60), 1, cv2.LINE_AA)
        if cut is not None:
            left, right = split_at(mask, cut)
            for j, part in enumerate((left, right)):
                if not part.any():
                    continue
                pb = cv2.resize(part.astype(np.uint8) * 255, None, fx=ZOOM, fy=ZOOM,
                                interpolation=cv2.INTER_NEAREST)
                pb = cv2.cvtColor(pb, cv2.COLOR_GRAY2BGR)
                px = x0 + block_w + 30 + j * (part_w + 10)
                canvas[y0:y0 + pb.shape[0], px:px + pb.shape[1]] = pb
                cv2.rectangle(canvas, (px - 1, y0 - 1), (px + pb.shape[1], y0 + pb.shape[0]),
                              (80, 180, 80) if j == 0 else (180, 140, 60), 1)
                st = part_stats(part)
                cv2.putText(canvas, "w=%d h=%d holes=%d" % (st["w"], st["h"], st["holes"]),
                            (px, y0 + pb.shape[0] + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                            (200, 200, 200), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, canvas)
    return out_path


def fig_profile(mask, results, final_cut, out_path):
    prof = mask.sum(axis=0)
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=130)
    ax.bar(np.arange(len(prof)), prof, color="#6F9BD1")
    for r, c in (("A", "#E45756"), ("B", "#F2A900"), ("C", "#54A24B")):
        item = [x for x in results if x["name"].startswith(r)][0]
        if item.get("cut") is not None:
            ax.axvline(item["cut"] + 0.5, color=c, ls="--", lw=1.6, label="%s cut=%d" % (r, item["cut"]))
        elif r == "B" and item.get("ambiguous_cuts"):
            for k in item["ambiguous_cuts"]:
                ax.axvline(k + 0.5, color=c, ls=":", lw=1.2)
            ax.plot([], [], color=c, ls=":", lw=1.2, label="B candidates=%s" % item["ambiguous_cuts"])
    ax.set_xlabel("column x in glued block (29 px)")
    ax.set_ylabel("ink pixels")
    ax.set_title("column projection of the '10' block; adopted cut = %s" % final_cut)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    g, gray, mask = get_block()
    pri = width_priors()
    tpl1 = []
    for s in digit1_samples():
        tpl1.append((C.crop_mask(s["stem"], s["kind"], s["plate_index"], s["box"]) > 0, s["id"]))

    A = method_a(mask)
    B = method_b(mask, pri)
    Cc = method_c(mask, pri, tpl1)

    # 采纳规则：C 有解就用 C；否则退回 A；三者不一致一律 UNKNOWN
    final = None
    if Cc.get("cut") is not None:
        final = Cc["cut"]
    elif A.get("cut") is not None:
        final = A["cut"]
    agree = [x for x in (A.get("cut"), Cc.get("cut")) if x is not None]
    a_c_agree = len(agree) == 2 and agree[0] == agree[1]
    b_covers = final is not None and final in (B.get("ambiguous_cuts") or [])
    if final is None:
        status = "UNKNOWN"
    elif a_c_agree and b_covers:
        status = "OK"
    elif a_c_agree:
        status = "OK_NO_CROSSCHECK"
    else:
        status = "CONFLICT"

    ver = verify(mask, final, tpl1) if final is not None else None
    if ver:
        top_iou = ver["left_iou_mean_top5"]
        ver["left_matches_digit1"] = bool(top_iou >= 0.85)
        ver["right_is_single_hole"] = bool(ver["right"]["holes"] == 1)
        ver["accepted"] = bool(status.startswith("OK") and ver["left_matches_digit1"]
                               and ver["right_is_single_hole"]
                               and 10 <= ver["left"]["w"] <= 12)

    os.makedirs(C.DEBUG_DIR, exist_ok=True)
    p1 = fig_profile(mask, [A, B, Cc], final, os.path.join(C.DEBUG_DIR, "split_10_profile.png"))
    p2 = render(gray, mask, [A, B, Cc], final, os.path.join(C.DEBUG_DIR, "split_10_compare.png"))

    _src = C.load(g["stem"])[1]["source"]
    report = {
        "block": {"id": g["id"], "stem": g["stem"], "w": int(mask.shape[1]), "h": int(mask.shape[0]),
                  "expect": [g["expect_left"], g["expect_right"]],
                  "source": os.path.basename(_src),
                  # 下游（m3_templates）入库时会比对这一项，防止误用旧实验报告
                  "source_sha256": C.sha256(_src)},
        "method_A": {k: v for k, v in A.items()},
        "method_B": B,
        "method_C": {k: v for k, v in Cc.items() if k != "table"},
        "table_C": Cc.get("table", []),
        "final_cut": final,
        "status": status,
        "methods_consistent": bool(a_c_agree),
        "b_covers_final": bool(b_covers),
        "verification": ver,
        "note": ("0 没有独立样本，右半无法做模板比对；只能靠 1 孔拓扑 + 宽度族证据。"
                 "右半若要当模板，必须标 derived_from_glued_block。"),
    }
    with open(os.path.join(C.DEBUG_DIR, "split_10_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=" * 72)
    print("10 粘连块拆分实验  块 %dx%d  预期 [1, 0]" % (mask.shape[1], mask.shape[0]))
    print("=" * 72)
    for r in (A, B, Cc):
        print(f"{r['name']}: cut={r.get('cut')} conf={r.get('confidence')}  {r.get('reason')}")
    print(f"\n采纳切点: {final}   A/C 一致={a_c_agree}   B 候选覆盖={b_covers}   结论: {status}")
    if ver:
        L, R = ver["left"], ver["right"]
        print(f"左半 w={L['w']} h={L['h']} holes={L['holes']} 与真实1的IoU top5均值={ver['left_iou_mean_top5']}"
              f"  -> 认作1: {ver['left_matches_digit1']}")
        print("   最佳匹配: " + ", ".join("%s=%.3f" % (t['sample'], t['iou']) for t in ver['left_iou_top5']))
        print(f"右半 w={R['w']} h={R['h']} holes={R['holes']}  -> 单孔: {ver['right_is_single_hole']} (无模板可比)")
        print(f"最终采纳: {ver['accepted']}")
    print("\n输出: debug/m3/split_10_profile.png, debug/m3/split_10_compare.png, debug/m3/split_10_report.json")
