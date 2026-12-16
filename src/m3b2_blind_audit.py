"""M3-B.2 盲测可执行性审计（只读，不打标签，不跑分类器）。

目的：在写任何盲测代码之前，先确认 S17/S18 这两关能不能做成一次"真盲测"。
本脚本只做四件事：
  1. 登记两关的图、ROI、字块产物（sha256 / 板数 / 字块数 / 几何分布）；
  2. 检查"标签是否存在"，以及仓库里有没有出现过 S17/S18 的标注产物；
  3. 检查隔离关系：S17/S18 的字块位图与 S16 训练池是否存在逐像素重复、
     以及 N1 特征空间的近重复（IoU 阈值）；
  4. 检查冻结模块与已发布快照一致（没被本轮或之前偷偷改动）。

设计约束：
  · 不打标签、不推断标签。输出里**不出现任何数字类别**，
    也**不出现命中的 S16 样本 ID**——否则等于用训练集反推标签，盲测当场失效。
  · 不修改任何冻结模块，只读 out/ 与 templates/。
  · 断言失败则退出码 1。
"""
import hashlib
import json
import os
import shutil
import tempfile

import cv2
import numpy as np

import m3_common as C
import m3_templates as T

ROOT = C.ROOT
OUT_JSON = os.path.join(C.DEBUG_DIR, "m3b2_blind_audit.json")
STEMS = list(C.S_VERIFY)
NEAR_IOU = 0.95
SAME_IOU = 0.999

FAILED = []
CHECKS = []


def chk(name, ok, detail=""):
    CHECKS.append({"name": name, "ok": bool(ok), "detail": str(detail)})
    if not ok:
        FAILED.append(name)
    print("[%s] %s %s" % ("PASS" if ok else "FAIL", name, detail))
    return bool(ok)


def sha_bytes(arr):
    a = np.ascontiguousarray(arr.astype(np.uint8))
    return hashlib.sha256(a.tobytes() + str(a.shape).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ---------- 训练池（S16，只读） ----------
pool_items = T.build_samples()
pool_masks = [it["mask"].astype(bool) for it in pool_items]
pool_n1 = np.stack([(T.normalize(m, "N1_h24_center") > 0) for m in pool_masks])
pool_exact = set(sha_bytes(m) for m in pool_masks)
pool_prov = [it["meta"]["provenance"] for it in pool_items]
N_FORMAL = sum(1 for p in pool_prov if p == "S16_independent")
N_DERIVED = sum(1 for p in pool_prov if p != "S16_independent")


def iou_vs_pool(mask_bool):
    n = (T.normalize(mask_bool, "N1_h24_center") > 0)
    inter = np.logical_and(pool_n1, n).sum(axis=(1, 2))
    union = pool_n1.sum(axis=(1, 2)) + n.sum() - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    return float(iou.max()), sha_bytes(mask_bool) in pool_exact


def cc_count(mask_bool):
    n, _ = cv2.connectedComponents(mask_bool.astype(np.uint8), connectivity=8)
    return int(n - 1)


def clip_flags(kind, band_entry, content):
    """（保留但不再使用）字块窗口是否顶到 plate.content 边界。

    实测：每块板的首/末字块天然与 content 边界重合（content 就是字块并集），
    因此逐 band 判断裁切必然误报，本审计改用 M2 自己登记的 bleed 指标。
    """
    return False, False


# ---------- 逐关登记 ----------
def audit_stem(stem):
    roi = json.load(open(os.path.join(C.OUT_DIR, stem, "roi.json"), encoding="utf-8"))
    cb = json.load(open(os.path.join(C.OUT_DIR, stem, "char_bands.json"), encoding="utf-8"))
    src = os.path.join(ROOT, "new photo", stem + ".png")
    rows = []
    for kind in ("row", "col"):
        key = "row_plates" if kind == "row" else "col_plates"
        for i in range(15):
            boxes = C.char_boxes(stem, kind, i)
            for k, box in enumerate(boxes):
                if box is None:
                    rows.append({"kind": kind, "plate": i, "band": k, "empty": True})
                    continue
                mask = C.crop_mask(stem, kind, i, box) > 0
                mx, exact = iou_vs_pool(mask)
                rows.append({
                    "kind": kind, "plate": i, "band": k,
                    "w": int(box["w"]), "h": int(box["h"]), "ink": int(box["ink"]),
                    "cc": cc_count(mask),
                    "exact_dup_in_S16": bool(exact),
                    "max_iou_S16": round(mx, 4),
                    "mask_sha256": sha_bytes(mask),
                })
    live = [r for r in rows if not r.get("empty")]
    w = np.array([r["w"] for r in live])
    ious = np.array([r["max_iou_S16"] for r in live])
    med_w = float(np.median(w))

    m2 = None
    mp = os.path.join(ROOT, "debug", "m2", stem, "metrics.json")
    if os.path.exists(mp):
        th = json.load(open(mp, encoding="utf-8")).get("thresholds") or {}
        ks = sorted(th.keys(), key=lambda s: int(s))
        lo = ks[0]
        m2 = {"thresholds_available": ks, "lowest_t": lo,
              "bands_row_at_lowest": th[lo]["bands_row"],
              "bands_col_at_lowest": th[lo]["bands_col"],
              "max_band_w_at_lowest": th[lo]["max_band_w"],
              "bleed_at_lowest": th[lo]["bleed"],
              "n_comp_at_lowest": th[lo]["n_comp"],
              "final_threshold_12_absent": 12 not in [int(k) for k in ks]}
    return {
        "stem": stem,
        "image": {"path": os.path.relpath(src, ROOT).replace("\\", "/"),
                  "sha256": file_sha(src), "bytes": os.path.getsize(src)},
        "roi": {"ok": roi.get("ok"), "board_source": (roi.get("board") or {}).get("source"),
                "row_plates": len(roi.get("row_plates") or []),
                "col_plates": len(roi.get("col_plates") or [])},
        "n_bands": len(live), "n_empty_bands": len(rows) - len(live),
        "per_plate_bands": {
            "row": [sum(1 for r in live if r["kind"] == "row" and r["plate"] == i) for i in range(15)],
            "col": [sum(1 for r in live if r["kind"] == "col" and r["plate"] == i) for i in range(15)],
        },
        "geom": {"w_min": int(w.min()), "w_med": med_w, "w_max": int(w.max()),
                 "h_min": min(r["h"] for r in live), "h_max": max(r["h"] for r in live),
                 "ink_min": min(r["ink"] for r in live), "ink_max": max(r["ink"] for r in live),
                 "cc_ge2": sum(1 for r in live if r["cc"] >= 2)},
        "overlap_S16": {"n_bands": len(ious),
                        "exact": sum(1 for r in live if r["exact_dup_in_S16"]),
                        "iou_ge_0.999": int((ious >= SAME_IOU).sum()),
                        "iou_ge_0.95": int((ious >= NEAR_IOU).sum()),
                        "max_iou": round(float(ious.max()), 4),
                        "p50_iou": round(float(np.median(ious)), 4),
                        "p10_iou": round(float(np.percentile(ious, 10)), 4),
                        "lt_0.90": int((ious < 0.90).sum())},
        "flags": {
            "wide_candidates": [{"kind": r["kind"], "plate": r["plate"], "band": r["band"],
                                 "w": r["w"], "cc": r["cc"]}
                                for r in live if r["w"] >= max(2.0 * med_w, 18)],
            "thin_candidates": [{"kind": r["kind"], "plate": r["plate"], "band": r["band"], "w": r["w"]}
                                for r in live if r["w"] <= 3],
            "multi_cc": [{"kind": r["kind"], "plate": r["plate"], "band": r["band"],
                          "cc": r["cc"], "w": r["w"], "h": r["h"]}
                         for r in live if r["cc"] >= 2],
        },
        "bands": rows,
        "m2_metrics": m2,
    }


# ---------- 标签存在性 ----------
LABEL_WORDS = ("label", "ground_truth", "annotation", "gt_", "target_digit")


def looks_like_label_store(p):
    """判断一个文件是不是"结构化标签存储"，而不是随便提到 S17/S18 的文档。"""
    low = os.path.basename(p).lower()
    if any(t in low for t in ("labels_", "label_", "gt_", "ground_truth", "annotation")):
        return True
    if p.lower().endswith(".json"):
        try:
            obj = json.load(open(p, encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if isinstance(obj, dict):
            rows, cols = obj.get("rows"), obj.get("cols")
            if isinstance(rows, list) and isinstance(cols, list) \
                    and len(rows) == 15 and len(cols) == 15:
                return True
    return False


def scan_labels():
    """扫仓库，找是否存在 S17/S18 的结构化标注产物。

    区分两件事：
      · 文本提到这两关（文档/指标/报告都可能提到）——不算标签；
      · 结构化标签（rows/cols 各 15 条，或文件名带 labels_/gt_）——这才算标签。
    排除本审计自己写出的文件，否则会自己把自己判成"有标签"。
    """
    hits, mentions = [], []
    own = {"debug/m3/m3b2_blind_audit.json", "src/m3b2_blind_audit.py"}
    for dirpath, dirnames, filenames in os.walk(ROOT):
        rel = os.path.relpath(dirpath, ROOT).replace("\\", "/")
        if rel.split("/")[0] in ("out", ".git", "templates"):
            continue
        for fn in filenames:
            if not fn.lower().endswith((".json", ".md", ".txt", ".csv")):
                continue
            p = os.path.join(dirpath, fn)
            relf = (rel + "/" + fn).lstrip("./")
            if relf in own or os.path.getsize(p) > (6 << 20):
                continue
            try:
                txt = open(p, encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            for stem in STEMS:
                if stem in txt or stem in fn:
                    rec = {"file": relf, "stem": stem,
                           "structured_label_store": bool(looks_like_label_store(p))}
                    mentions.append(rec)
                    if rec["structured_label_store"]:
                        hits.append(rec)
                    break
    return hits, mentions


FROZEN = ["inkmask.py", "char_bands.py", "layout.py", "roi.py", "m2_foreground.py",
          "m2_regression.py", "m3_common.py", "m3_templates.py", "m3_split.py",
          "m3b1_classifier.py", "m3b1_metrics.py"]


def frozen_integrity():
    snap = os.path.normpath(os.path.join(ROOT, "..", "shuzhi_publish", "03_src"))
    out = []
    for fn in FROZEN:
        a = os.path.join(ROOT, "src", fn)
        b = os.path.join(snap, fn)
        same = os.path.exists(b) and file_sha(a) == file_sha(b)
        out.append({"file": fn, "same_as_published_snapshot": bool(same),
                    "sha256_16": file_sha(a)[:16]})
    return out


def templates_hold_verify():
    bad = []
    for dirpath, _, filenames in os.walk(C.TPL_DIR):
        for fn in filenames:
            if any(s in fn for s in STEMS):
                bad.append(os.path.relpath(os.path.join(dirpath, fn), ROOT))
    return bad


# ---------- 负测试 ----------
def negative_tests():
    res = []
    probe = pool_masks[0]

    mx, exact = iou_vs_pool(probe)
    res.append({"name": "N1 把训练池样本自身当新样本，必须命中逐像素重复",
                "expected": "exact=True 且 IoU>=0.999",
                "got": {"exact": bool(exact), "max_iou": round(mx, 4)},
                "detected": bool(exact and mx >= SAME_IOU)})

    fl = probe.copy()
    ys, xs = np.where(fl)
    fl[int(ys[0]), int(xs[0])] = False
    mx2, exact2 = iou_vs_pool(fl)
    res.append({"name": "N2 单像素篡改：逐像素检测失效，但 IoU>=0.95 近似检测仍命中",
                "expected": "exact=False 且 IoU>=0.95",
                "got": {"exact": bool(exact2), "max_iou": round(mx2, 4)},
                "detected": bool((not exact2) and mx2 >= NEAR_IOU)})

    tmp = tempfile.mkdtemp(prefix="m3b2_")
    fake = os.path.join(tmp, "labels_%s.json" % STEMS[0])
    json.dump({"stem": STEMS[0], "rows": [[1]] * 15, "cols": [[2]] * 15},
              open(fake, "w", encoding="utf-8"))
    hit = STEMS[0] in open(fake, encoding="utf-8").read() and looks_like_label_store(fake)
    shutil.rmtree(tmp, ignore_errors=True)
    res.append({"name": "N3 伪造的标注文件必须被'标签探测器'发现",
                "expected": "hit=True",
                "got": {"hit": bool(hit)}, "detected": bool(hit)})
    return res


def main():
    print("== 训练池（S16，只读）：总数 %d（independent %d / derived %d）"
          % (len(pool_items), N_FORMAL, N_DERIVED))
    audits = []
    for stem in STEMS:
        print("== 登记 %s" % stem)
        audits.append(audit_stem(stem))
    a17, a18 = audits[0], audits[1]

    s17 = {r["mask_sha256"] for r in a17["bands"] if not r.get("empty")}
    s18 = {r["mask_sha256"] for r in a18["bands"] if not r.get("empty")}
    cross = {"s17_unique_masks": len(s17), "s18_unique_masks": len(s18),
             "mutual_same_pixel": len(s17 & s18)}

    for a in audits:
        chk("%s ROI 可用" % a["stem"], a["roi"]["ok"] is True,
            "board_source=%s" % a["roi"]["board_source"])
        chk("%s 30 块提示板齐全" % a["stem"],
            a["roi"]["row_plates"] == 15 and a["roi"]["col_plates"] == 15,
            "rows=%d cols=%d" % (a["roi"]["row_plates"], a["roi"]["col_plates"]))
        chk("%s 字块数与分板明细自洽" % a["stem"],
            a["n_bands"] == sum(a["per_plate_bands"]["row"]) + sum(a["per_plate_bands"]["col"]),
            "n_bands=%d" % a["n_bands"])
        mm = a.get("m2_metrics") or {}
        chk("%s M2 登记的字块总数与 M3 产物一致" % a["stem"],
            mm.get("bands_row_at_lowest", -1) + mm.get("bands_col_at_lowest", -1) == a["n_bands"],
            "M2 t=%s: %s+%s vs M3 %d（终值阈值 12 未进 M2 指标）"
            % (mm.get("lowest_t"), mm.get("bands_row_at_lowest"),
               mm.get("bands_col_at_lowest"), a["n_bands"]))
        chk("%s 原图 sha256 与 SAMPLE_INVENTORY 登记一致" % a["stem"],
            a["image"]["sha256"].upper() in (
                "54A6C395B11D91F0404B77C4256FB467F8C33AC98551DD2374B8BBA58A2E5B07",
                "6DAD76500B8B869CBB8860AB034D0230DF521238F7138610B7A11C373CD789F2"),
            a["image"]["sha256"][:16])

    hits, mentions = scan_labels()
    chk("仓库内不存在 S17/S18 的结构化标注产物", len(hits) == 0,
        "提及关卡的文本 %d 个（均为文档/指标），结构化标签 %d 个" % (len(mentions), len(hits)))
    chk("人工标注表只覆盖 S16", len(C.ANN_ROWS) == 15 and len(C.ANN_COLS) == 15,
        "ANN_ROWS=%d ANN_COLS=%d, template=%s" % (len(C.ANN_ROWS), len(C.ANN_COLS), C.S_TEMPLATE))

    bad = templates_hold_verify()
    chk("模板库中不含 S17/S18 任何字形", len(bad) == 0, "%d 个命中" % len(bad))

    fi = frozen_integrity()
    bad_f = [x["file"] for x in fi if not x["same_as_published_snapshot"]]
    chk("冻结模块与已发布快照 v3.4.0-m3b1 逐字节一致", len(bad_f) == 0,
        "检查 %d 个文件，不一致 %s" % (len(fi), bad_f or "无"))

    nt = negative_tests()
    for t in nt:
        chk("负测试：%s" % t["name"], t["detected"], t["got"])

    def has_digit_key(o):
        if isinstance(o, dict):
            return any(k.lower() in ("digit", "label", "true_label", "pred") for k in o) \
                or any(has_digit_key(v) for v in o.values())
        if isinstance(o, list):
            return any(has_digit_key(v) for v in o)
        return False

    # 结构自检必须在写盘之前跑，否则这条断言不会进 JSON（历史教训：JSON 里 17 条、控制台 18 条）

    payload = {
        "stage": "M3-B.2-prep: blind-test feasibility audit",
        "generated_by": "src/m3b2_blind_audit.py",
        "scope": "read-only; no labels, no classifier run",
        "policy": {
            "no_label_fields": True,
            "no_S16_sample_id_in_output": True,
            "reason": "输出里若出现类别或命中样本 ID，等于用训练集反推标签，盲测失效",
        },
        "pool_S16": {"total": len(pool_items), "independent": N_FORMAL, "derived": N_DERIVED,
                     "unique_mask_sha": len(set(sha_bytes(m) for m in pool_masks))},
        "per_stem": audits,
        "cross_stem": cross,
        "labels": {"annotation_tables": {"rows": len(C.ANN_ROWS), "cols": len(C.ANN_COLS),
                                         "source_stem": C.S_TEMPLATE},
                   "text_hits": mentions,
                   "ground_truth_available": False},
        "frozen_integrity": fi,
        "negative_tests": nt,
        "assertions": CHECKS,
        "assertions_failed": len(FAILED),
    }
    chk("审计输出不含任何类别字段", not has_digit_key(payload), "checked recursively on full payload")
    payload["assertions"] = CHECKS           # 这条断言本身也要进 JSON
    payload["assertions_failed"] = len(FAILED)

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    json.dump(payload, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n断言 %d 项，失败 %d；负测试 %d 项，漏过 %d"
          % (len(CHECKS), len(FAILED), len(nt), sum(1 for t in nt if not t["detected"])))
    if FAILED:
        raise SystemExit(1)


if __name__ == "__main__":
    main()



