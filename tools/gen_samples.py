"""Write the synthetic sample traces. Deterministic: random.Random(113) is the only randomness."""
import math
import os
import random
import sys

G = 9.80665
RATE = 50
HEADER = "trace,subject,t_s,ax,ay,az,label\n"
CLASSES = ["STILL", "WALK", "RUN", "SHAKE"]


def signal(label, t, rng, amp, frq):
    """Return (ax, ay, az) at time t for one class."""
    sd = {"STILL": 0.05, "WALK": 0.3, "RUN": 0.6, "SHAKE": 0.4}[label]
    ax, ay, az = rng.gauss(0, sd), rng.gauss(0, sd), G + rng.gauss(0, sd)
    tp = 2 * math.pi * t * frq
    if label == "WALK":
        az += 2.0 * amp * math.sin(tp * 1.9)
        ax += 1.0 * amp * math.sin(tp * 0.95)
    elif label == "RUN":
        az += 6.0 * amp * math.sin(tp * 2.8)
        ax += 2.5 * amp * math.sin(tp * 1.4)
    elif label == "SHAKE":
        ax += 8.0 * amp * math.sin(tp * 6.0)
    return ax, ay, az


def row(name, sub, t, a, label):
    return "%s,%s,%.3f,%s,%s,%s,%s\n" % (name, sub, t, *("" if v is None else "%.3f" % v for v in a), label)


def make_trace(name, sub, segments, rng, amp, frq):
    """segments: list of (label, seconds). Return a list of [t, ax, ay, az, label]."""
    out, i = [], 0
    for label, secs in segments:
        for _ in range(int(secs * RATE)):
            i += 1
            t = i / RATE
            out.append([t, *signal(label, t, rng, amp, frq), label])
    return out


def fmt(name, subs, recs):
    if isinstance(subs, str):
        subs = [subs] * len(recs)
    return HEADER + "".join(row(name, s, r[0], r[1:4], r[4]) for s, r in zip(subs, recs))


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="\n") as fh:
        fh.write(text)


def generate(outdir):
    rng = random.Random(113)
    n = 0
    for s in range(1, 7):
        amp, frq = 0.9 + 0.04 * s, 0.97 + 0.01 * s
        for label in CLASSES:
            n += 1
            name = "DEMO-T%03d" % n
            recs = make_trace(name, "S%02d" % s, [(label, 30)], rng, amp, frq)
            write(os.path.join(outdir, "traces", name + ".csv"), fmt(name, "S%02d" % s, recs))
    amp, frq = 0.9 + 0.04 * 6, 0.97 + 0.01 * 6
    recs = make_trace("DEMO-T025", "S06", [("WALK", 12), ("RUN", 12)], rng, amp, frq)
    write(os.path.join(outdir, "traces", "DEMO-T025.csv"), fmt("DEMO-T025", "S06", recs))

    # planted defects: 200 WALK samples each, subject S01
    d = os.path.join(outdir, "defects", "traces")

    def base(name):
        return make_trace(name, "S01", [("WALK", 4)], rng, 1.0, 1.0)

    r = base("DEFECT-T001")  # TRC001: two timestamps swapped
    r[100][0], r[101][0] = r[101][0], r[100][0]
    write(os.path.join(d, "DEFECT-T001.csv"), fmt("DEFECT-T001", "S01", r))
    r = base("DEFECT-T002")  # TRC002: 0.5 s gap
    for x in r[100:]:
        x[0] += 0.5
    write(os.path.join(d, "DEFECT-T002.csv"), fmt("DEFECT-T002", "S01", r))
    r = base("DEFECT-T003")  # TRC003: empty ay
    text = fmt("DEFECT-T003", "S01", r).split("\n")
    cells = text[51].split(",")
    cells[4] = ""
    text[51] = ",".join(cells)
    write(os.path.join(d, "DEFECT-T003.csv"), "\n".join(text))
    r = base("DEFECT-T004")  # TRC004: five samples at about +16 g (157.000 m/s^2) on ax
    for x in r[60:65]:
        x[1] = 157.0
    write(os.path.join(d, "DEFECT-T004.csv"), fmt("DEFECT-T004", "S01", r))
    r = base("DEFECT-T005")  # TRC005: label JOG
    for x in r:
        x[4] = "JOG"
    write(os.path.join(d, "DEFECT-T005.csv"), fmt("DEFECT-T005", "S01", r))
    r = base("DEFECT-T006")  # TRC006: subjects S01 and S02 in one trace
    write(os.path.join(d, "DEFECT-T006.csv"), fmt("DEFECT-T006", ["S01"] * 100 + ["S02"] * 100, r))


if __name__ == "__main__":
    generate(sys.argv[1] if len(sys.argv) > 1 else "samples")
