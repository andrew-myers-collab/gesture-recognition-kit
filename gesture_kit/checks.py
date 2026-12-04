"""Data checks TRC001 to TRC006 (see README for the table)."""
from collections import namedtuple

from .io import Trace
from .labels import LABELS

G = 9.80665
Finding = namedtuple("Finding", "code severity trace message")


def has_error(findings):
    return any(f.severity == "error" for f in findings)


def check_trace(trace, rate=50.0, range_g=16.0):
    out = []
    name = trace.name
    rows = trace.rows

    # TRC003: empty, non-numeric, NaN, or infinite values
    bad = [(r.n, c) for r in rows for c, v in (("t_s", r.t), ("ax", r.ax), ("ay", r.ay), ("az", r.az)) if v is None]
    if bad:
        out.append(Finding("TRC003", "error", name, "%d bad value(s); first at row %d column %s" % (len(bad), bad[0][0], bad[0][1])))

    # TRC001: time must rise strictly
    prev = None
    back = []
    steps = []
    for r in rows:
        if r.t is None:
            continue
        if prev is not None:
            if r.t <= prev:
                back.append(r.n)
            else:
                steps.append(r.t - prev)
        prev = r.t
    if back:
        out.append(Finding("TRC001", "error", name, "t_s not strictly rising at row %d (%d time(s))" % (back[0], len(back))))

    # TRC002: step differs from 1/rate by more than 10%
    nominal = 1.0 / rate
    off = [s for s in steps if abs(s - nominal) > 0.1 * nominal]
    if off:
        out.append(Finding("TRC002", "warning", name, "%d time step(s) off nominal %.4f s; largest %.3f s" % (len(off), nominal, max(off))))

    # TRC004: saturation, 3 or more samples in a row on one axis
    limit = range_g * G
    runs = 0
    for axis in ("ax", "ay", "az"):
        n = 0
        for r in rows:
            v = getattr(r, axis)
            if v is not None and abs(v) >= limit:
                n += 1
                if n == 3:
                    runs += 1
            else:
                n = 0
    if runs:
        out.append(Finding("TRC004", "warning", name, "%d saturated run(s) at |a| >= %g g" % (runs, range_g)))

    # TRC005: label outside the label set
    labs = sorted({r.label for r in rows if r.label not in LABELS})
    if labs:
        out.append(Finding("TRC005", "error", name, "unknown label(s): %s" % ", ".join(repr(x) for x in labs)))

    # TRC006: more than one subject
    subs = sorted({r.subject for r in rows})
    if len(subs) > 1:
        out.append(Finding("TRC006", "error", name, "more than one subject: %s" % ", ".join(subs)))
    return out


def check_traces(traces, rate=50.0, range_g=16.0):
    out = []
    for t in traces:
        out.extend(check_trace(t, rate, range_g))
    return out
