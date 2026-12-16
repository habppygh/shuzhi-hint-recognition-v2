"""M3-A.2：M3-B 数据划分方案（按提示板分组留出），只用统计事实，不训练任何分类器。

**M3-A.2 修正**：M3-A.1 的 `folds()` 是"按板名排序后轮流分配"（`fs[j % k]`），
不是 sklearn 的 GroupKFold，已在 M3-A.2 换成 `sklearn.model_selection.GroupKFold`。
旧的轮询结果归档在 `debug/m3/m3b_split_plan_roundrobin_superseded.json`，不删除。
"""
import json
import os

import numpy as np
import sklearn
from sklearn.model_selection import GroupKFold

import m3_common as C
import m3_templates as T

items = T.build_samples()
indep = [it for it in items if it["meta"]["provenance"] == "S16_independent"]

plate_key = lambda it: "%s%02d" % ("R" if it["meta"]["plate_kind"] == "row" else "C",
                                  it["meta"]["plate_index"])
plates = sorted({plate_key(it) for it in indep})

# 每个数字分布在多少块板
dist = {}
for d in range(10):
    its = [it for it in indep if it["digit"] == d]
    dist[str(d)] = {
        "n": len(its),
        "n_plates": len({plate_key(it) for it in its}),
        "plates": sorted({plate_key(it) for it in its}),
    }

# 板 -> 该板含有的数字集合（用于确认分组时不会拆散同板字符）
plate_digits = {}
for p in plates:
    plate_digits[p] = sorted({it["digit"] for it in indep if plate_key(it) == p})

# 真正的 GroupKFold：以板 ID 为 groups，同板字符必然同折；不为数字分布手工调折。
_groups = np.array([plate_key(it) for it in indep])
_y = np.array([it["digit"] for it in indep])
_X = np.arange(len(indep))


def folds(k):
    gkf = GroupKFold(n_splits=k)
    fs = {}
    for i, (_, te) in enumerate(gkf.split(_X, _y, _groups)):
        fs[i] = sorted({plate_key(indep[j]) for j in te})
    return fs


out = {"n_plates": len(plates), "digits": dist, "plate_digits": plate_digits, "folds": {},
       "generator": "sklearn.model_selection.GroupKFold",
       "sklearn_version": sklearn.__version__}
print("=" * 96)
print("M3-B 数据划分方案（按提示板分组留出）  独立字形 %d  板 %d" % (len(indep), len(plates)))
print("=" * 96)
print(f"{'数字':<5}{'样本数':<7}{'分布板数':<9}{'板列表'}")
for d in range(10):
    e = dist[str(d)]
    if e["n"] == 0:
        print(f"{d:<5}{0:<7}{0:<9}{'NO SAMPLE'}")
        continue
    print(f"{d:<5}{e['n']:<7}{e['n_plates']:<9}{','.join(e['plates'])}")

for k in (5, 6):
    fs = folds(k)
    info = {}
    print(f"\n--- GroupKFold k={k}（同板字符必须同折）---")
    for d in (1, 2, 3, 4, 5, 6, 7, 8):
        test_n, train_n, usable = [], [], []
        for i in range(k):
            tp = set(fs[i])
            t_samples = [it for it in indep if it["digit"] == d and plate_key(it) in tp]
            r_samples = [it for it in indep if it["digit"] == d and plate_key(it) not in tp]
            test_n.append(len(t_samples))
            train_n.append(len(r_samples))
            usable.append(len(t_samples) > 0 and len(r_samples) > 0)
        info[str(d)] = {"test_per_fold": test_n, "train_per_fold": train_n,
                        "usable_folds": sum(usable)}
        print(f"  数字 {d}: 各折测试样本 {test_n}  训练样本 {train_n}  可用折 {sum(usable)}/{k}")
    out["folds"][str(k)] = info

# 每折的板名单（便于人工复核）
fs6 = folds(6)
out["fold_plates_k6"] = {str(i): fs6[i] for i in fs6}
print("\n--- k=6 的板分配 ---")
for i in range(6):
    print(f"  fold{i}: {', '.join(fs6[i])}")

# 单例与派生样本的处理声明
out["singletons"] = {str(d): {"n": dist[str(d)]["n"], "policy": "只输出诊断结果，不计为已验证类别"}
                     for d in (6, 7, 8)}
out["derived_0"] = {"policy": "强制 UNKNOWN，不计入准确率"}
out["digit_9"] = {"n": 0, "policy": "强制 UNKNOWN"}
out["derived_1_note"] = ("拆分得到的左半 1 与 43 个真实 1 的 IoU top5 均值 0.988，"
                         "但作为派生样本单独记录，不重复计入独立模板")

os.makedirs(C.DEBUG_DIR, exist_ok=True)
with open(os.path.join(C.DEBUG_DIR, "m3b_split_plan.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("\n输出: debug/m3/m3b_split_plan.json")
