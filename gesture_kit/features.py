"""The 22 window features. Order and names are fixed."""
import math
from functools import lru_cache

_CH = ("ax", "ay", "az", "m")
NAMES = [c + "_" + s for c in _CH for s in ("mean", "std", "min", "max")] + [
    "sma", "m_energy", "m_mcr", "m_domfreq", "m_dompow", "corr_xz"]


def _mean(v):
    return math.fsum(v) / len(v)


def _std(v, mean):
    return math.sqrt(math.fsum((x - mean) ** 2 for x in v) / len(v))


@lru_cache(maxsize=None)
def _tables(n):
    cos = [math.cos(2 * math.pi * j / n) for j in range(n)]
    sin = [math.sin(2 * math.pi * j / n) for j in range(n)]
    return cos, sin


def dominant(d, rate):
    """Return (frequency in Hz, power) of the strongest DFT bin k = 1..N/2."""
    n = len(d)
    cos, sin = _tables(n)
    best_k, best_p = 0, 0.0
    for k in range(1, n // 2 + 1):
        re = im = 0.0
        for i, x in enumerate(d):
            j = (k * i) % n
            re += x * cos[j]
            im += x * sin[j]
        p = re * re + im * im
        if p > best_p:  # strict: lowest k wins ties
            best_k, best_p = k, p
    if best_p < 1e-12:
        return 0.0, 0.0
    return best_k * rate / n, best_p * 2 / (n * n)


def compute(ax, ay, az, rate=50.0):
    n = len(ax)
    m = [math.sqrt(x * x + y * y + z * z) for x, y, z in zip(ax, ay, az)]
    out = []
    stats = {}
    for name, v in zip(_CH, (ax, ay, az, m)):
        mu = _mean(v)
        sd = _std(v, mu)
        stats[name] = (mu, sd)
        out += [mu, sd, min(v), max(v)]
    m_mean = stats["m"][0]
    d = [x - m_mean for x in m]
    sma = math.fsum(abs(x) + abs(y) + abs(z) for x, y, z in zip(ax, ay, az)) / n
    energy = math.fsum(x * x for x in d) / n
    cross = sum(1 for i in range(1, n) if (d[i - 1] >= 0) != (d[i] >= 0))
    mcr = cross / (n - 1) if n > 1 else 0.0
    freq, power = dominant(d, rate)
    (mx, sx), (mz, sz) = stats["ax"], stats["az"]
    if sx == 0 or sz == 0:
        corr = 0.0
    else:
        cov = math.fsum((x - mx) * (z - mz) for x, z in zip(ax, az)) / n
        corr = cov / (sx * sz)
    return out + [sma, energy, mcr, freq, power, corr]
