"""Confusion matrix, per-class metrics, accuracy, macro-F1, Cohen's kappa (Cohen 1960)."""


def compute(true, pred):
    labels = sorted(set(true) | set(pred))
    cm = {t: {p: 0 for p in labels} for t in labels}
    for t, p in zip(true, pred):
        cm[t][p] += 1
    n = len(true)
    per = {}
    for c in labels:
        row = sum(cm[c].values())
        col = sum(cm[t][c] for t in labels)
        tp = cm[c][c]
        prec = tp / col if col else None
        rec = tp / row if row else None
        f1 = 2 * prec * rec / (prec + rec) if prec is not None and rec is not None and prec + rec > 0 else None
        per[c] = {"precision": prec, "recall": rec, "f1": f1, "support": row}
    acc = sum(cm[c][c] for c in labels) / n if n else None
    defined = [v["f1"] for v in per.values() if v["f1"] is not None]
    macro = sum(defined) / len(defined) if defined else None
    kappa = None
    if n:
        pe_num = sum(sum(cm[c].values()) * sum(cm[t][c] for t in labels) for c in labels)
        if pe_num != n * n:
            pe = pe_num / (n * n)
            kappa = (acc - pe) / (1 - pe)
    return {"labels": labels, "cm": cm, "per_class": per, "accuracy": acc, "macro_f1": macro,
            "macro_n": len(defined), "classes": len(labels), "kappa": kappa, "n": n}
