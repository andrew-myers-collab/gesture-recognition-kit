"""Cut a trace into fixed windows with overlap."""
from collections import Counter
from dataclasses import dataclass

from .labels import LABELS


@dataclass
class Window:
    trace: str
    subject: str
    start_s: float
    label: str
    ax: list
    ay: list
    az: list


def make_windows(trace, window=128, hop=64, purity=0.8):
    """Return (windows, purity_dropped, tail_samples)."""
    rows = trace.usable()
    n = len(rows)
    count = (n - window) // hop + 1 if n >= window else 0
    tail = n - ((count - 1) * hop + window) if count else n
    out = []
    dropped = 0
    for i in range(count):
        seg = rows[i * hop:i * hop + window]
        counts = Counter(r.label for r in seg)
        top = max(counts.values())
        label = next(x for x in LABELS if counts.get(x, 0) == top)  # sorted-first on ties
        if top / window < purity:
            dropped += 1
            continue
        out.append(Window(trace.name, trace.subject, seg[0].t, label,
                          [r.ax for r in seg], [r.ay for r in seg], [r.az for r in seg]))
    return out, dropped, tail
