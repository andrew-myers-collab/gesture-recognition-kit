"""Read trace CSV files. Bad values become None so the checks can report them."""
import csv
import math
import os
from dataclasses import dataclass

from .labels import LABELS

HEADER = ["trace", "subject", "t_s", "ax", "ay", "az", "label"]


@dataclass
class Row:
    n: int  # data row number, starts at 1
    subject: str
    t: object  # float or None
    ax: object
    ay: object
    az: object
    label: str

    def numbers_ok(self):
        return None not in (self.t, self.ax, self.ay, self.az)


@dataclass
class Trace:
    name: str
    path: str
    rows: list

    @property
    def subject(self):
        return self.rows[0].subject if self.rows else ""

    def usable(self):
        """Rows with valid numbers and a known label."""
        return [r for r in self.rows if r.numbers_ok() and r.label in LABELS]


def _num(text):
    try:
        v = float(text)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def trace_files(path):
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        files = sorted(os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(".csv"))
        if not files:
            raise ValueError("no .csv files in " + path)
        return files
    raise FileNotFoundError("path not found: " + path)


def read_trace(path):
    """Read one trace file. Raise ValueError on a bad header or a short row."""
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None or [h.strip() for h in header] != HEADER:
            raise ValueError("bad header in %s (expected %s)" % (path, ",".join(HEADER)))
        for line in reader:
            if not line:
                continue
            if len(line) != len(HEADER):
                raise ValueError("%s: row %d has %d columns" % (path, len(rows) + 1, len(line)))
            tr, sub, t, ax, ay, az, lab = [c.strip() for c in line]
            rows.append(Row(len(rows) + 1, sub, _num(t), _num(ax), _num(ay), _num(az), lab))
    name = os.path.splitext(os.path.basename(path))[0]
    with open(path, newline="", encoding="utf-8-sig") as fh:
        next(fh)
        first = next(csv.reader(fh), None)
        if first and first[0].strip():
            name = first[0].strip()
    return Trace(name, path, rows)


def load_traces(path):
    return [read_trace(p) for p in trace_files(path)]
