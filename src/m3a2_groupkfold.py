"""M3-A.2：用 sklearn.model_selection.GroupKFold 重做按提示板分组，并逐条断言。

替换 M3-A.1 里的轮询分组（`fs[j % k].append(p)`）——那不是 GroupKFold，
只是"按板名排序后轮流分配"：碰巧同板字符同折，但不是 sklearn 的分组算法，
而且 k=6 时板与折的对应关系跟真实 GroupKFold 不同。

本脚本只做划分与断言：不训练分类器，不补样本，不造样本，不为凑分布手工调折。
"""
import json
import os

import numpy as np
import sklearn
from sklearn.model_selection import GroupKFold

import m3_common as C
import m3_templates as T

K = 5
OUT_JSON = os.path.join(C.DEBUG_DIR, "m3a2_groupkfold.json")
OUT_MD = os.path.join(C.DEBUG_DIR, "m3a2_tables.md")


def plate_key(it):
    m = it["meta"]
    return "%s%02d" % ("R" if m["plate_kind"] == "row" else "C", m["plate_index"])


items = T.build_samples()
indep = [it for it in items if it["meta"]["provenance"] == "S16_independent"]
derived = [it for it in items if it["meta"]["provenance"] != "S16_independent"]

groups = np.array([plate_key(it) for it in indep])
y = np.array([it["digit"] for it in indep])
X = np.arange(len(indep))

plates = sorted(set(groups.tolist()))
print("=" * 100)
print("M3-A.2  GroupKFold 重做   独立字形 %d  板 %d  sklearn %s"
      % (len(indep), len(plates), sklearn.__version__))
print("=" * 100)

gkf = GroupKFold(n_splits=K)
splits = [(tr.tolist(), te.tolist()) for tr, te in gkf.split(X, y, groups)]

folds = []
for i, (tr, te) in enumerate(splits):
    folds.append({
        "fold": i,
        "train_idx": tr,
        "test_idx": te,
        "train_plates": sorted({groups[j] for j in tr}),
        "test_plates": sorted({groups[j] for j in te}),
        "n_train": len(tr),
        "n_test": len(te),
    })

# ---------------- 断言 ----------------
checks = []


def check(name, cond, detail):
    checks.append({"name": name, "pass": bool(cond), "detail": detail})
    print(("  [PASS] " if cond else "  [FAIL] ") + name + "  " + detail)


test_plate_union = sorted({p for f in folds for p in f["test_plates"]})
check("A1 全部 30 块板都进入测试集",
      test_plate_union == plates,
      "%d/%d 块板" % (len(test_plate_union), len(plates)))

cnt = {}
for f in folds:
    for p in f["test_plates"]:
        cnt[p] = cnt.get(p, 0) + 1
check("A2 每块板只属于一个测试折",
      len(cnt) == len(plates) and all(v == 1 for v in cnt.values()),
      "板数 %d，最大出现次数 %d" % (len(cnt), max(cnt.values()) if cnt else 0))

seen = {}
for f in folds:
    for j in f["test_idx"]:
        seen[j] = seen.get(j, 0) + 1
check("A3 每个独立字符恰好进入一次测试集",
      set(seen) == set(range(len(indep))) and all(v == 1 for v in seen.values()),
      "覆盖 %d/%d，每样本次数均为 1：%s"
      % (len(seen), len(indep), all(v == 1 for v in seen.values())))

disjoint = all(len(set(f["train_idx"]) & set(f["test_idx"])) == 0 for f in folds)
check("A4 训练集与测试集无样本交集", disjoint, "5 折全部互斥" if disjoint else "存在交集")

cross = [{"fold": f["fold"], "plates": sorted(set(f["train_plates"]) & set(f["test_plates"]))}
         for f in folds if set(f["train_plates"]) & set(f["test_plates"])]
check("A5 同一提示板不跨折", not cross, "违规折数 %d" % len(cross))

per_digit = {}
hard_viol, soft_viol = [], []
for d in range(10):
    rows, usable = [], 0
    for f in folds:
        te = [indep[j] for j in f["test_idx"] if indep[j]["digit"] == d]
        tr = [indep[j] for j in f["train_idx"] if indep[j]["digit"] == d]
        rows.append({"fold": f["fold"], "n_test": len(te), "n_train": len(tr),
                     "test_plates": sorted({plate_key(it) for it in te})})
        if len(te) > 0 and len(tr) > 0:
            usable += 1
        if len(te) > 0 and len(tr) == 0:
            (hard_viol if d in (1, 2, 3, 4, 5) else soft_viol).append(
                {"digit": d, "fold": f["fold"], "n_test": len(te)})
    per_digit[str(d)] = {
        "n": sum(r["n_test"] for r in rows),
        "n_plates": len({p for r in rows for p in r["test_plates"]}),
        "usable_folds": usable,
        "per_fold": rows,
    }

check("A6 硬断言：1~5 的任一测试折，训练折中存在同类",
      not hard_viol,
      "违规 %d 处" % len(hard_viol) if not hard_viol
      else json.dumps(hard_viol, ensure_ascii=False))
if soft_viol:
    print("  [NOTE] 6/7/8 软违规 %d 处（该板进测试折时训练折无同类，属结构性缺口，不是划分错误）：%s"
          % (len(soft_viol), json.dumps(soft_viol, ensure_ascii=False)))

sample_fold = {}
for f in folds:
    for j in f["test_idx"]:
        sample_fold[indep[j]["meta"]["sample_id"]] = f["fold"]

out = {
    "stage": "M3-A.2",
    "generator": "sklearn.model_selection.GroupKFold",
    "sklearn_version": sklearn.__version__,
    "n_splits": K,
    "group_key": "plate id (R00..R14 / C00..C14)",
    "n_samples": len(indep),
    "n_plates": len(plates),
    "plates": plates,
    "folds": folds,
    "per_digit": per_digit,
    "assertions": checks,
    "hard_violations": hard_viol,
    "soft_violations": soft_viol,
    "sample_to_fold": sample_fold,
    "derived_samples": [it["meta"]["sample_id"] for it in derived],
    "policy": {
        "0": "强制 UNKNOWN，不进准确率分母",
        "9": "无样本，强制 UNKNOWN",
        "6/7/8": "单例，只报诊断，不计为已验证类别",
        "5": "4 板 4 样本，不要求 5 折都有测试样本",
        "derived_1": "拆分左半 1 单独记录，不重复计入独立模板",
    },
}

os.makedirs(C.DEBUG_DIR, exist_ok=True)
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

# ---------------- 表格 ----------------
lines = ["### 每折板分配（sklearn GroupKFold, k=%d）" % K, "",
         "| fold | 训练板数 | 测试板数 | 测试板 |", "| --- | --- | --- | --- |"]
for f in folds:
    lines.append("| %d | %d | %d | %s |" % (f["fold"], len(f["train_plates"]),
                                            len(f["test_plates"]), ", ".join(f["test_plates"])))
lines += ["", "### 各数字每折训练 / 测试样本数", "",
          "| 数字 | 样本 | 板数 | 可用折 | 测试 n（fold0~4） | 训练 n（fold0~4） |",
          "| --- | --- | --- | --- | --- | --- |"]
for d in range(10):
    e = per_digit[str(d)]
    if e["n"] == 0:
        lines.append("| %d | 0 | 0 | 0/5 | 无样本 | 无样本 |" % d)
        continue
    te_n = [r["n_test"] for r in e["per_fold"]]
    tr_n = [r["n_train"] for r in e["per_fold"]]
    lines.append("| %d | %d | %d | %d/5 | %s | %s |"
                 % (d, e["n"], e["n_plates"], e["usable_folds"], te_n, tr_n))
lines += ["", "### 断言执行结果", "", "| 断言 | 结果 | 说明 |", "| --- | --- | --- |"]
for c in checks:
    lines.append("| %s | %s | %s |" % (c["name"], "PASS" if c["pass"] else "FAIL", c["detail"]))
lines += ["", "### 每折测试板名单", ""]
for f in folds:
    lines.append("- fold%d：%s" % (f["fold"], ", ".join(f["test_plates"])))
with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print("\n各数字覆盖：")
for d in range(10):
    e = per_digit[str(d)]
    if e["n"] == 0:
        print("  %d: 无样本" % d)
    else:
        print("  %d: 样本 %d  板 %d  可用折 %d/5  测试分布 %s"
              % (d, e["n"], e["n_plates"], e["usable_folds"],
                 [r["n_test"] for r in e["per_fold"]]))
print("\n输出: %s" % OUT_JSON)
print("输出: %s" % OUT_MD)
