"""M3-A.1 三组负向/一致性自检：闸门拒绝能力、坐标修正前后差异、备份是否生效。"""
import copy
import json
import os

import numpy as np

import m3_common as C
import m3_templates as T
import m3_split as S

rep = json.load(open(os.path.join(C.DEBUG_DIR, "split_10_report.json"), encoding="utf-8"))
g, gray, gmask = S.get_block()

print("=== A. 闸门正向（当前真实报告）===")
ok, why = T._split_gate(g, rep)
print("  accept =", ok, " reasons =", why)

print("\n=== B. 闸门负向：逐项破坏报告，必须全部被拒 ===")
cases = []
r = copy.deepcopy(rep); r["status"] = "CONFLICT"; cases.append(("status=CONFLICT", r))
r = copy.deepcopy(rep); r["status"] = "OK_NO_CROSSCHECK"; cases.append(("status=OK_NO_CROSSCHECK", r))
r = copy.deepcopy(rep); r["verification"]["accepted"] = False; cases.append(("accepted=False", r))
r = copy.deepcopy(rep); r["final_cut"] = None; cases.append(("final_cut=None", r))
r = copy.deepcopy(rep); r["final_cut"] = 0; cases.append(("final_cut=0 越界", r))
r = copy.deepcopy(rep); r["block"]["source_sha256"] = "0" * 64; cases.append(("sha256 不匹配（旧报告）", r))
r = copy.deepcopy(rep); del r["block"]["source_sha256"]; cases.append(("缺 sha256", r))
r = copy.deepcopy(rep); r["block"]["w"] = 31; cases.append(("块宽不符", r))
r = copy.deepcopy(rep); r["block"]["id"] = "11-035706-099_R09_0"; cases.append(("块 id 不符", r))
for name, rr in cases:
    ok, why = T._split_gate(g, rr)
    print(f"  {name:<24} accept={ok}  截住理由: {why[0] if why else '!! 未拦截'}")
    assert ok is False, "闸门漏过: " + name
print(f"  -> {len(cases)} 个负向用例全部被拒")

print("\n=== C. derived 0 坐标：修正前后对比 ===")
k = rep["final_cut"]
left, right = S.split_at(gmask, k)
ys, xs = np.where(right)
x_img, y_img, _, _ = C.img_xy(g["stem"], g["kind"], g["plate_index"], g["box"])
old_x, old_y = x_img + k + 1, y_img
new_x, new_y = x_img + k + 1 + int(xs.min()), y_img + int(ys.min())
print("  right-patch 内部起点 xs.min()=%d  ys.min()=%d" % (xs.min(), ys.min()))
print("  旧公式 bbox=(%d,%d)  新公式 bbox=(%d,%d)  差异=(%d,%d)"
      % (old_x, old_y, new_x, new_y, new_x - old_x, new_y - old_y))
assert (old_x, old_y) == (new_x, new_y), "本次坐标公式差异非零，需在报告中说明"
print("  本次两式相同（右半紧贴块顶边且从 x=k+1 起就有墨迹），但新式对一般情况安全")

print("\n=== D. 模板库备份 ===")
bak = os.path.join(os.path.dirname(C.TPL_DIR), "_backup")
if os.path.isdir(bak):
    for d in sorted(os.listdir(bak)):
        n = sum(len(f) for _, _, f in os.walk(os.path.join(bak, d)))
        print("  ", d, "files=", n)
else:
    print("  无备份目录（首次构建时库不存在，属正常）")
idx = json.load(open(os.path.join(C.TPL_DIR, "index.json"), encoding="utf-8"))
print("  index.backup_of_previous =", idx.get("backup_of_previous"))
print("  index.scheme =", idx["scheme"], " 0 状态:", idx["digits"]["0"].get("status"))

print("\n=== E. 模板库内 derived 0 元数据 ===")
d0 = json.load(open(os.path.join(C.TPL_DIR, "0", "11-035706-099_R08_SPLIT0.json"), encoding="utf-8"))
for key in ("sample_id", "provenance", "split_cut", "split_origin_in_block", "bbox_in_image",
            "split_status", "split_accepted", "split_report_sha256", "normalize_scheme"):
    print("  %-24s %s" % (key, d0.get(key)))
print("\n全部自检通过")
