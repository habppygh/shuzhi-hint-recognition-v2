"""M3-B.1 指标计算：混淆矩阵、每类 P/R/F1、宏平均 / 加权平均。

只做纯计算，不读取任何文件，不改任何冻结模块。
"""


def confusion(y_true, y_pred, labels):
    """labels 顺序即行列顺序：行 = 真实，列 = 预测。"""
    L = list(labels)
    idx = {d: i for i, d in enumerate(L)}
    m = [[0] * len(L) for _ in L]
    for t, p in zip(y_true, y_pred):
        m[idx[t]][idx[p]] += 1
    return m


def prf(matrix, labels):
    """按混淆矩阵算每类 precision / recall / f1 / support。"""
    L = list(labels)
    n = len(L)
    total = sum(sum(r) for r in matrix)
    per = {}
    for i, d in enumerate(L):
        tp = matrix[i][i]
        col = sum(matrix[r][i] for r in range(n))
        row = sum(matrix[i])
        prec = tp / col if col else 0.0
        rec = tp / row if row else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per[str(d)] = {"precision": round(prec, 4), "recall": round(rec, 4),
                       "f1": round(f1, 4), "support": row}
    macro = {
        "precision": round(sum(v["precision"] for v in per.values()) / n, 4),
        "recall": round(sum(v["recall"] for v in per.values()) / n, 4),
        "f1": round(sum(v["f1"] for v in per.values()) / n, 4),
    }
    weighted = {}
    for k in ("precision", "recall", "f1"):
        s = sum(per[str(d)][k] * per[str(d)]["support"] for d in L)
        weighted[k] = round(s / total, 4) if total else 0.0
    return {"per_class": per, "macro": macro, "weighted": weighted, "n": total}


def accuracy(y_true, y_pred):
    if not y_true:
        return None
    ok = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    return round(ok / len(y_true), 4)


def percentile(vals, q):
    """线性插值分位数，避免依赖 numpy 版本差异。"""
    if not vals:
        return None
    xs = sorted(vals)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def summary(vals):
    if not vals:
        return None
    return {
        "n": len(vals),
        "mean": round(sum(vals) / len(vals), 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
        "p25": round(percentile(vals, 0.25), 4),
        "p50": round(percentile(vals, 0.50), 4),
        "p75": round(percentile(vals, 0.75), 4),
        "p90": round(percentile(vals, 0.90), 4),
    }
