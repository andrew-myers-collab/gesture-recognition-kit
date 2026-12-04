import os
import tempfile

HEADER = "trace,subject,t_s,ax,ay,az,label\n"


def write_trace(folder, name, rows, subject="S01", header=HEADER):
    """rows: list of (t, ax, ay, az, label) with strings or numbers."""
    path = os.path.join(folder, name + ".csv")
    with open(path, "w", newline="\n") as fh:
        fh.write(header)
        for r in rows:
            fh.write("%s,%s,%s\n" % (name, subject, ",".join(str(v) for v in r)))
    return path


def good_rows(n=10, label="WALK"):
    return [("%.3f" % ((i + 1) * 0.02), 0.0, 0.0, 9.80665, label) for i in range(n)]


def tmpdir():
    return tempfile.TemporaryDirectory()
