"""CART-style binary tree with Gini impurity (after Breiman et al. 1984)."""
from collections import Counter

EPS = 1e-12


def _gini_counts(counts, n):
    return 1.0 - sum((c / n) ** 2 for c in counts.values()) if n else 0.0


def gini(labels):
    return _gini_counts(Counter(labels), len(labels))


def _majority(y):
    counts = Counter(y)
    top = max(counts.values())
    return min(lab for lab in counts if counts[lab] == top)


def best_split(X, y, min_leaf=1):
    """Return (gain, feature, threshold) or None."""
    n = len(y)
    parent = gini(y)
    best = None
    for f in range(len(X[0])):
        order = sorted(range(n), key=lambda i: X[i][f])
        left, right = Counter(), Counter(y)
        for pos in range(n - 1):
            i = order[pos]
            left[y[i]] += 1
            right[y[i]] -= 1
            v, nxt = X[i][f], X[order[pos + 1]][f]
            if v == nxt:
                continue
            nl, nr = pos + 1, n - pos - 1
            if nl < min_leaf or nr < min_leaf:
                continue
            thr = (v + nxt) / 2
            if thr >= nxt:
                thr = v
            gain = parent - nl / n * _gini_counts(left, nl) - nr / n * _gini_counts(right, nr)
            if best is None or gain > best[0] + EPS:  # ties keep lowest feature, lowest threshold
                best = (gain, f, thr)
    return best


def build(X, y, max_depth=6, min_leaf=2, depth=0):
    n = len(y)
    leaf = {"leaf": _majority(y), "n": n}
    if len(set(y)) == 1 or depth >= max_depth or n < 2 * min_leaf:
        return leaf
    best = best_split(X, y, min_leaf)
    if best is None or best[0] <= EPS:
        return leaf
    _, f, thr = best
    li = [i for i in range(n) if X[i][f] <= thr]
    ri = [i for i in range(n) if X[i][f] > thr]
    return {"f": f, "thr": thr,
            "left": build([X[i] for i in li], [y[i] for i in li], max_depth, min_leaf, depth + 1),
            "right": build([X[i] for i in ri], [y[i] for i in ri], max_depth, min_leaf, depth + 1)}


def predict(node, x):
    while "leaf" not in node:
        node = node["left"] if x[node["f"]] <= node["thr"] else node["right"]
    return node["leaf"]
