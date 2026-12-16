"""M3-A 任务3+4：真实字符模板库 + 归一化方案比较。

模板库结构（templates/digits/<digit>/）：
  <sample_id>_src.png   原图彩色小图（直接来自截图，可追溯）
  <sample_id>_bin.png   原始二值（native 尺寸，未缩放）
  <sample_id>_norm.png  归一化后（32×32）
  <sample_id>.json      元数据：来源图/SHA256/板/字块/绝对坐标/原始宽高/是否贴边/来源标记
  mean.png              该类样本归一化后的平均图（仅作参考，不是分类器）

纪律：
  · 只用 S16。S07/S54 一个像素都不进（代码里硬性断言）。
  · 粘连块本身不进库；`0` 的样本来自拆分后的右半，必须标 derived_from_glued_block。
  · 归一化方案由类内紧凑度/类间间隔的数据选，不凭喜好。
"""
import glob
import json
import os
import shutil
import time

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import m3_common as C
import m3_split as S

CANVAS = 32
TARGET = 24

SCHEMES = {
    "N1_h24_center": "等比缩放到高 24，保持宽高比，按外接框中心贴到 32x32",
    "N2_fit24": "等比缩放到最长边 24，保持宽高比，居中贴到 32x32",
    "N3_native_centroid": "不缩放，按墨迹质心平移到 32x32（保留原始像素）",
    "N5_h24_centroid": "等比缩放到高 24 + 按墨迹质心对齐（轮廓归一化）",
    "N4_stretch24": "强行拉伸到 24x24（负对照，故意破坏宽高比）",
}


def _paste(canvas, img, cx, cy):
    h, w = img.shape
    x0 = int(round(cx - w / 2.0))
    y0 = int(round(cy - h / 2.0))
    x0 = max(0, min(CANVAS - w, x0))
    y0 = max(0, min(CANVAS - h, y0))
    canvas[y0:y0 + h, x0:x0 + w] = img


def normalize(mask_bool, scheme, canvas=CANVAS, target=TARGET,
              interp=cv2.INTER_LINEAR, thr=128):
    """interp / thr 默认保持 N1 原行为；M3-A.1 的稳定性实验会传其它值做对照。"""
    m = (mask_bool.astype(np.uint8)) * 255
    ys, xs = np.where(m > 0)
    if len(ys) == 0:
        return np.zeros((canvas, canvas), np.uint8)
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = m.shape
    out = np.zeros((canvas, canvas), np.uint8)

    if scheme in ("N1_h24_center", "N5_h24_centroid"):
        s = target / float(h)
        nw, nh = max(1, int(round(w * s))), target
    elif scheme == "N2_fit24":
        s = target / float(max(h, w))
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    elif scheme == "N4_stretch24":
        nw, nh = target, target
    elif scheme == "N3_native_centroid":
        nw, nh = w, h
    else:
        raise ValueError(scheme)

    if (nw, nh) != (w, h):
        r = cv2.resize(m, (nw, nh), interpolation=interp)
        if interp != cv2.INTER_NEAREST:
            r = ((r >= thr).astype(np.uint8)) * 255
    else:
        r = m

    if scheme in ("N3_native_centroid", "N5_h24_centroid"):
        ys2, xs2 = np.where(r > 0)
        cx, cy = xs2.mean(), ys2.mean()
        _paste(out, r, cx, cy)
    else:
        _paste(out, r, canvas / 2.0, canvas / 2.0)
    return out


def iou(a, b):
    A, B = a > 0, b > 0
    u = (A | B).sum()
    return float((A & B).sum()) / u if u else 0.0


def _split_gate(g, rep):
    """derived `0` 入库闸门：拆分实验必须四项同时成立，否则禁止入库。

    只判 final_cut 非空是不够的 —— 研究报告可能是旧的、可能是 CONFLICT 状态、
    也可能来自另一张截图。任一不满足都拒绝，宁可缺 `0` 也不要污染模板库。
    """
    reasons = []
    k = rep.get("final_cut")
    if k is None:
        reasons.append("final_cut 为空")
    if rep.get("status") != "OK":
        reasons.append("status=%s（要求 OK，实际可能是 CONFLICT/UNKNOWN/OK_NO_CROSSCHECK）"
                       % rep.get("status"))
    ver = rep.get("verification") or {}
    if ver.get("accepted") is not True:
        reasons.append("verification.accepted 不是 true")
    blk = rep.get("block") or {}
    if blk.get("id") != g.get("id"):
        reasons.append("报告块 id=%s 与当前块 %s 不一致" % (blk.get("id"), g.get("id")))
    src = C.load(g["stem"])[1]["source"]
    if blk.get("source") and blk["source"] != os.path.basename(src):
        reasons.append("报告来源截图=%s 与当前=%s 不一致" % (blk.get("source"), os.path.basename(src)))
    if blk.get("source_sha256"):
        if blk["source_sha256"] != C.sha256(src):
            reasons.append("报告 source_sha256 与当前截图不符（疑似旧实验报告）")
    else:
        reasons.append("报告缺少 source_sha256，无法证明来源")
    if blk.get("w") != g["box"]["w"] or blk.get("h") != g["box"]["h"]:
        reasons.append("报告块尺寸 %sx%s 与当前块 %sx%s 不一致"
                       % (blk.get("w"), blk.get("h"), g["box"]["w"], g["box"]["h"]))
    if k is not None and not (0 < k < g["box"]["w"] - 1):
        reasons.append("final_cut=%s 越界" % k)
    return (len(reasons) == 0), reasons


def build_samples():
    """收集 S16 独立字形 + 拆分得到的 0。返回 [(digit, mask, meta), ...]"""
    ins = C.instances()
    items = []
    for x in ins:
        if x["glued"] or x.get("anomaly"):
            continue
        mask = C.crop_mask(x["stem"], x["kind"], x["plate_index"], x["box"]) > 0
        x_img, y_img, w_img, h_img = C.img_xy(x["stem"], x["kind"], x["plate_index"], x["box"])
        items.append({
            "digit": x["digit"],
            "mask": mask,
            "meta": {
                "sample_id": x["id"],
                "digit": x["digit"],
                "provenance": "S16_independent",
                "source_image": os.path.basename(C.load(x["stem"])[1]["source"]),
                "source_sha256": C.sha256(C.load(x["stem"])[1]["source"]),
                "plate_kind": x["kind"],
                "plate_index": x["plate_index"],
                "band_index": x["band"],
                "clue": x.get("clue"),
                "bbox_in_image": {"x": x_img, "y": y_img, "w": w_img, "h": h_img},
                "native_w": int(mask.shape[1]),
                "native_h": int(mask.shape[0]),
                "ink_px": int(mask.sum()),
            },
        })
    # 拆分得到的 0 —— 必须通过闸门
    g, gray, gmask = S.get_block()
    rep_path = os.path.join(C.DEBUG_DIR, "split_10_report.json")
    rep = json.load(open(rep_path, encoding="utf-8"))
    ok, reasons = _split_gate(g, rep)
    if not ok:
        print("[derived-0] 拒绝入库: " + " / ".join(reasons))
    else:
        k = rep["final_cut"]
        left, right = S.split_at(gmask, k)
        ys, xs = np.where(right)
        # 右半在块内的真实起点（不能假设 xs.min()==0）
        rx, ry = k + 1 + int(xs.min()), int(ys.min())
        right_t = right[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        x_img, y_img, _, _ = C.img_xy(g["stem"], g["kind"], g["plate_index"], g["box"])
        items.append({
            "digit": 0,
            "mask": right_t,
            "meta": {
                "sample_id": g["id"].replace("_0", "_SPLIT0"),
                "digit": 0,
                "provenance": "derived_from_glued_block",
                "source_image": os.path.basename(C.load(g["stem"])[1]["source"]),
                "source_sha256": C.sha256(C.load(g["stem"])[1]["source"]),
                "plate_kind": g["kind"],
                "plate_index": g["plate_index"],
                "band_index": g["band"],
                "clue": 10,
                "split_cut": k,
                "split_origin_in_block": {"x": rx, "y": ry},
                "split_report": "debug/m3/split_10_report.json",
                "split_report_sha256": C.sha256(rep_path),
                "split_status": rep.get("status"),
                "split_accepted": bool((rep.get("verification") or {}).get("accepted")),
                # 绝对坐标必须加上右半在块内的真实偏移，否则裁出来的不是这个字形
                "bbox_in_image": {"x": x_img + rx, "y": y_img + ry,
                                  "w": int(right_t.shape[1]), "h": int(right_t.shape[0])},
                "native_w": int(right_t.shape[1]),
                "native_h": int(right_t.shape[0]),
                "ink_px": int(right_t.sum()),
                "note": "0 无独立样本，本样本由 10 粘连块按 C 方案切出；不可当作独立真实样本",
            },
        })
    return items


def _within(arr):
    """类内平均两两距离（1 - IoU）。"""
    if len(arr) < 2:
        return None
    ds = [1 - iou(arr[i], arr[j]) for i in range(len(arr)) for j in range(i + 1, len(arr))]
    return float(np.mean(ds))


def _means(norm, digits):
    return {d: (np.mean(np.stack([(a > 0).astype(np.float32) for a in norm[d]]), axis=0) > 0.5)
            for d in digits}


def _min_between(means, digits):
    vals = []
    for i in range(len(digits)):
        for j in range(i + 1, len(digits)):
            vals.append(1 - iou(means[digits[i]], means[digits[j]]))
    return float(min(vals)) if vals else None


def compare_schemes(items):
    """归一化方案比较。

    M3-A.1 修正：类内与类间**必须使用同一个类别集合**。
    主比较只用"至少 2 个独立真实样本"的类别（S16 实际是 1~5），
    单例（6/7/8）与派生样本（0）放进扩展比较单独标注，不混入主比较。
    分离比只是描述性指标，不等于分类准确率。
    """
    prov_count = {}
    for it in items:
        if it["meta"]["provenance"] == "S16_independent":
            prov_count[it["digit"]] = prov_count.get(it["digit"], 0) + 1
    all_digits = sorted({it["digit"] for it in items})
    main_digits = [d for d in all_digits if prov_count.get(d, 0) >= 2]
    ext_digits = [d for d in all_digits if d not in main_digits]
    ext_note = {}
    for d in ext_digits:
        ps = {it["meta"]["provenance"] for it in items if it["digit"] == d}
        ext_note[d] = "single_independent" if "S16_independent" in ps else "derived_only"

    res = {}
    for name in SCHEMES:
        norm = {}
        for it in items:
            norm.setdefault(it["digit"], []).append(normalize(it["mask"], name))

        # ---- 主比较：同一类别集合 ----
        within_main = {d: _within(norm[d]) for d in main_digits}
        within_main = {k: v for k, v in within_main.items() if v is not None}
        means_main = _means(norm, main_digits)
        between_main = _min_between(means_main, main_digits)
        mean_within = float(np.mean(list(within_main.values())))

        # ---- 扩展比较：列出全部类别，但只作描述 ----
        within_ext = {}
        for d in all_digits:
            v = _within(norm[d])
            if v is not None:
                within_ext[d] = round(v, 4)
        means_all = _means(norm, all_digits)
        between_ext = _min_between(means_all, all_digits)

        one_w = None
        if norm.get(1):
            ws = []
            for a in norm[1]:
                ys, xs = np.where(a > 0)
                ws.append(xs.max() - xs.min() + 1 if len(xs) else 0)
            one_w = float(np.mean(ws))
        dist = []
        for it in items:
            h0, w0 = it["mask"].shape
            a = normalize(it["mask"], name)
            ys, xs = np.where(a > 0)
            if len(xs) == 0:
                continue
            w1 = xs.max() - xs.min() + 1
            h1 = ys.max() - ys.min() + 1
            dist.append(abs(np.log2((w1 / float(h1)) / (w0 / float(h0)))))
        res[name] = {
            "desc": SCHEMES[name],
            # 主比较（分子分母同类集）
            "main_digits": main_digits,
            "main_n_samples": int(sum(prov_count.get(d, 0) for d in main_digits)),
            "within_by_digit": {str(k): round(v, 4) for k, v in within_main.items()},
            "mean_within": round(mean_within, 4),
            "min_between": None if between_main is None else round(between_main, 4),
            "ratio_between_over_within": (round(between_main / mean_within, 3)
                                          if between_main is not None and mean_within else None),
            # 扩展比较（仅供参考，含单例与派生）
            "ext_within_by_digit": {str(k): v for k, v in within_ext.items()},
            "ext_min_between": None if between_ext is None else round(between_ext, 4),
            "ext_digits": ext_digits,
            "ext_note": {str(k): v for k, v in ext_note.items()},
            "digit1_mean_width_after_norm": None if one_w is None else round(one_w, 2),
            "aspect_distortion": round(float(np.mean(dist)), 4) if dist else None,
        }
    # 选择规则（先约束，后择优）：
    #   硬约束：宽高比失真 <= 0.15（log2 单位，约 ±11%），把"靠拉伸把 1 撑宽"这类方案排除。
    #   择优：在可行方案里取分离比最大；比值相同则优先按高度归一（更稳，见下）。
    feasible = [k for k, v in res.items()
                if v["aspect_distortion"] is not None and v["aspect_distortion"] <= 0.15]
    pool = feasible or list(res)
    ranked = sorted(pool, key=lambda k: (-(res[k]["ratio_between_over_within"] or 0), k != "N1_h24_center"))
    best = ranked[0]
    res[best]["chosen"] = True
    res["_selection"] = {
        "rule": "aspect_distortion<=0.15 为硬约束，其余按 between/within 分离比择优",
        "class_set_rule": "主比较的 within 与 between 使用完全相同的类别集合（>=2 个独立真实样本）",
        "metric_note": "分离比是描述性指标，不是分类准确率；扩展比较含单例/派生样本，不可与主比较混用",
        "feasible": feasible,
        "excluded": [k for k in res if k in SCHEMES and k not in feasible],
        "chosen": best,
    }
    return res, best


def _backup_library(root, keep=3):
    """重建模板库前先备份上一次的库，避免实验参数改动把可用产物直接覆盖掉。"""
    if not os.path.isdir(root):
        return None
    ts = time.strftime("%Y%m%d-%H%M%S")
    bdir = os.path.join(os.path.dirname(root), "_backup")
    os.makedirs(bdir, exist_ok=True)
    dst = os.path.join(bdir, "digits_%s" % ts)
    shutil.copytree(root, dst)
    olds = sorted(glob.glob(os.path.join(bdir, "digits_*")))[:-keep]
    for o in olds:
        shutil.rmtree(o, ignore_errors=True)
    return dst


def write_library(items, scheme, out_root=None):
    root = out_root or C.TPL_DIR
    backup = _backup_library(root)
    if os.path.isdir(root):
        shutil.rmtree(root)
    os.makedirs(root, exist_ok=True)
    index = {"scheme": scheme, "scheme_desc": SCHEMES[scheme], "canvas": CANVAS,
             "target": TARGET, "source": "S16 only",
             "backup_of_previous": os.path.basename(backup) if backup else None,
             "digits": {}}
    for d in range(10):
        ddir = os.path.join(root, str(d))
        os.makedirs(ddir, exist_ok=True)
        samples = [it for it in items if it["digit"] == d]
        index["digits"][str(d)] = {"n": len(samples), "samples": []}
        if not samples:
            index["digits"][str(d)]["status"] = "NO_REAL_SAMPLE"
            continue
        for it in samples:
            sid = it["meta"]["sample_id"]
            meta = dict(it["meta"])
            meta["normalize_scheme"] = scheme
            img = C.load(C.S_TEMPLATE)[0]
            b = it["meta"]["bbox_in_image"]
            src = img[b["y"]:b["y"] + b["h"], b["x"]:b["x"] + b["w"]].copy()

            cv2.imwrite(os.path.join(ddir, sid + "_src.png"), src)
            cv2.imwrite(os.path.join(ddir, sid + "_bin.png"), (it["mask"].astype(np.uint8)) * 255)
            cv2.imwrite(os.path.join(ddir, sid + "_norm.png"), normalize(it["mask"], scheme))
            with open(os.path.join(ddir, sid + ".json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
            index["digits"][str(d)]["samples"].append({
                "sample_id": sid, "provenance": meta["provenance"],
                "native_w": meta["native_w"], "native_h": meta["native_h"],
                "clue": meta.get("clue"), "plate": "%s%02d#%d" % (
                    "R" if meta["plate_kind"] == "row" else "C", meta["plate_index"], meta["band_index"]),
            })
        # 参考平均图
        arrs = [normalize(it["mask"], scheme) for it in samples]
        mean = (np.mean(np.stack([(a > 0).astype(np.float32) for a in arrs]), axis=0) > 0.5)
        cv2.imwrite(os.path.join(ddir, "mean.png"), mean.astype(np.uint8) * 255)
        index["digits"][str(d)]["status"] = "OK" if len(samples) >= 3 else "LOW_SAMPLE"
    with open(os.path.join(root, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    return index


def fig_orig_vs_norm(items, scheme, out_path, per_digit=6, zoom=4):
    sub = CANVAS * zoom   # 归一化画布 32，单元格必须按 32 算，否则会互相覆盖
    label_w, pad, header = 120, 8, 34
    W = label_w + per_digit * (sub * 2 + 6 + pad)
    H = header + 10 * (sub + 18)
    canvas = np.full((H, W, 3), 22, np.uint8)
    cv2.putText(canvas, "template check: left=original binary(native)  right=normalized(%s)" % scheme,
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
    for d in range(10):
        y0 = header + d * (sub + 18)
        ss = [it for it in items if it["digit"] == d][:per_digit]
        cv2.putText(canvas, "digit %d  n=%d" % (d, len([it for it in items if it["digit"] == d])),
                    (8, y0 + sub // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        if not ss:
            cv2.putText(canvas, "NO REAL SAMPLE", (label_w, y0 + sub // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 230), 1, cv2.LINE_AA)
            continue
        for j, it in enumerate(ss):
            a = (it["mask"].astype(np.uint8)) * 255
            b = normalize(it["mask"], scheme)
            A = cv2.cvtColor(cv2.resize(a, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
            B = cv2.cvtColor(cv2.resize(b, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
            x0 = label_w + j * (sub * 2 + 6 + pad)
            canvas[y0:y0 + A.shape[0], x0:x0 + A.shape[1]] = A
            x1 = x0 + A.shape[1] + 6
            canvas[y0:y0 + B.shape[0], x1:x1 + B.shape[1]] = B
            cv2.putText(canvas, it["meta"]["sample_id"].split("_")[-1], (x0, y0 + A.shape[0] + 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (170, 170, 170), 1, cv2.LINE_AA)
            if it["meta"]["provenance"] != "S16_independent":
                cv2.putText(canvas, "DERIVED", (x1 + 2, y0 + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (80, 80, 240), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, canvas)
    return out_path


def fig_norm_compare(res, best, out_path):
    names = list(SCHEMES)
    within = [res[n]["mean_within"] or 0 for n in names]
    ratio = [res[n]["ratio_between_over_within"] or 0 for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=130)
    x = np.arange(len(names))
    col = ["#54A24B" if n == best else "#7C8FA6" for n in names]
    axes[0].bar(x, within, color=col)
    axes[0].set_title("mean within-class distance (lower=better)")
    axes[1].bar(x, ratio, color=col)
    axes[1].set_title("between/within separation ratio (higher=better)")
    for ax in axes:
        ax.set_xticks(x, [n.replace("_", "\n") for n in names], fontsize=7)
        ax.grid(axis="y", alpha=.25)
    fig.suptitle("normalization comparison on S16 real samples (green = chosen)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    assert os.path.basename(C.S_TEMPLATE).startswith("MuMu-20261211-035706-099")
    items = build_samples()
    res, best = compare_schemes(items)
    idx = write_library(items, best)

    os.makedirs(C.DEBUG_DIR, exist_ok=True)
    p1 = fig_orig_vs_norm(items, best, os.path.join(C.DEBUG_DIR, "templates_orig_vs_norm.png"))
    p2 = fig_norm_compare(res, best, os.path.join(C.DEBUG_DIR, "norm_compare.png"))
    with open(os.path.join(C.DEBUG_DIR, "norm_compare.json"), "w", encoding="utf-8") as f:
        json.dump({"schemes": res, "chosen": best}, f, ensure_ascii=False, indent=2)

    print("=" * 84)
    print("归一化方案比较（S16 真实样本，%d 个）" % len(items))
    print("主比较类别集合: %s（within/between 同集合）  n=%d"
          % (res[best]["main_digits"], res[best]["main_n_samples"]))
    print("扩展类别（单列，不混入主比较）: %s" % res[best]["ext_note"])
    print("=" * 84)
    print(f"{'方案':<22}{'类内均值':<11}{'类间最小':<11}{'分离比':<9}{'形状失真':<10}{'1归一化宽'}")
    for n in SCHEMES:
        r = res[n]
        print(f"{n:<22}{str(r['mean_within']):<11}{str(r['min_between']):<11}"
              f"{str(r['ratio_between_over_within']):<9}{str(r['aspect_distortion']):<10}"
              f"{r['digit1_mean_width_after_norm']}")
    sel = res["_selection"]
    print("\n选择规则:", sel["rule"])
    print("可行方案:", sel["feasible"])
    print("被排除:", sel["excluded"], "（形状失真超限，比值高也是假优势）")
    print(f"选定: {best}  ——  {SCHEMES[best]}")
    print("\n模板库（templates/digits/）:")
    for d in range(10):
        e = idx["digits"][str(d)]
        print(f"  {d}: n={e['n']:<3} {e.get('status')}")
    print("\n输出: debug/m3/templates_orig_vs_norm.png, debug/m3/norm_compare.png, debug/m3/norm_compare.json")
