"""
M2 回归比对：t20 基线（out/baseline_t20） vs 新方案（out/visualizations，t12 + 去残渣）

比对口径与 char_bands 完全一致：按板内 ROI 投影切字，比字块的起点 a0、终点 a1、宽度。
任何一处字块数变化 = 切字退化，必须解释。
"""
from __future__ import annotations

import json
import os
import sys

ROOT = r"D:\shuzhi"
VIZ = os.path.join(ROOT, "out", "visualizations")
BASE = os.path.join(ROOT, "out", "baseline_t20")

STEMS = ["MuMu-20261211-035706-099", "MuMu-20261211-230729-516", "MuMu-20261211-231556-517",
         "MuMu-20261205-151436-982", "MuMu-20261204-012608-784"]


def flat(doc: dict) -> dict:
    out = {}
    for key, kind in (("row_plates", "R"), ("col_plates", "C")):
        for p in doc.get(key, []):
            out[f"{kind}{p['i']:02d}"] = {"bands": [(g["a0"], g["a1"]) for g in p["bands"]],
                                          "adv": [s["advance"] for s in p["steps"]],
                                          "gap": [s["edge_gap"] for s in p["steps"]]}
    return out


def main() -> int:
    total_plates = 0
    bad = 0
    dmax = 0
    adv_changed = []
    for stem in STEMS:
        a = flat(json.load(open(os.path.join(BASE, f"{stem}.json"), encoding="utf-8")))
        b = flat(json.load(open(os.path.join(VIZ, stem, "char_bands.json"), encoding="utf-8")))
        diffs = []
        for k in sorted(a):
            total_plates += 1
            ba, bb = a[k]["bands"], b[k]["bands"]
            if len(ba) != len(bb):
                bad += 1
                diffs.append(f"{k}: 字块数 {len(ba)} -> {len(bb)}")
                continue
            d = max((max(abs(x0 - y0), abs(x1 - y1)) for (x0, x1), (y0, y1) in zip(ba, bb)), default=0)
            dmax = max(dmax, d)
            if d:
                diffs.append(f"{k}: 边界偏移 {d}px")
            if a[k]["adv"] != b[k]["adv"]:
                adv_changed.append((stem, k, a[k]["adv"], b[k]["adv"]))
        print(f"### {stem}  改变的字块: {len(diffs)} 处")
        for line in diffs[:12]:
            print("   ", line)

    print(f"\n汇总：板 {total_plates} 块，字块数变化 {bad} 处，最大边界偏移 {dmax}px")
    print(f"advance 变化的板：{len(adv_changed)}")
    for stem, k, o, n in adv_changed[:15]:
        print(f"   {stem[-13:]} {k}: {o} -> {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
