"""k-nearest-neighbor vote (Cover and Hart 1967). Inputs are already scaled."""
import math
from collections import defaultdict


def predict(train_x, train_y, k, x):
    dist = [(math.sqrt(math.fsum((a - b) ** 2 for a, b in zip(t, x))), i) for i, t in enumerate(train_x)]
    dist.sort()  # equal distances: lower training index first
    near = dist[:k]
    votes = defaultdict(int)
    total = defaultdict(float)
    for d, i in near:
        votes[train_y[i]] += 1
        total[train_y[i]] += d
    top = max(votes.values())
    tied = [lab for lab in votes if votes[lab] == top]
    return min(tied, key=lambda lab: (total[lab], lab))  # lowest distance sum, then name
