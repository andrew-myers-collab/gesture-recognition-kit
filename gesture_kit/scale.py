"""z-score scaling. Fit on training data only."""
import math


def fit(X):
    n = len(X)
    mean, std = [], []
    for j in range(len(X[0])):
        col = [x[j] for x in X]
        mu = math.fsum(col) / n
        sd = math.sqrt(math.fsum((v - mu) ** 2 for v in col) / n)
        mean.append(mu)
        std.append(sd if sd != 0 else 1.0)
    return mean, std


def apply(x, mean, std):
    return [(v - m) / s for v, m, s in zip(x, mean, std)]
