"""Format the metrics and the findings as text, CSV, or JSON. Round only here."""
import csv
import io
import json


def f3(v):
    return "n/a" if v is None else "%.3f" % v


def findings_text(findings):
    return "".join("%s %s %s: %s\n" % (f.code, f.severity, f.trace, f.message) for f in findings)


def findings_json(findings):
    return [f._asdict() for f in findings]


def text(m, findings=()):
    labels = m["labels"]
    w = max([len(x) for x in labels] + [5, 6]) + 2
    lines = ["true\\pred".ljust(w + 4) + "".join(x.rjust(w) for x in labels) + "total".rjust(w)]
    for t in labels:
        row = m["cm"][t]
        lines.append(t.ljust(w + 4) + "".join(str(row[p]).rjust(w) for p in labels) + str(sum(row.values())).rjust(w))
    cols = [sum(m["cm"][t][p] for t in labels) for p in labels]
    lines.append("total".ljust(w + 4) + "".join(str(c).rjust(w) for c in cols) + str(m["n"]).rjust(w))
    lines.append("")
    for c in labels:
        p = m["per_class"][c]
        lines.append("%-8sprec %s  rec %s  f1 %s  support %d" % (c, f3(p["precision"]), f3(p["recall"]), f3(p["f1"]), p["support"]))
    lines.append("")
    lines.append("accuracy %s  macro-F1 %s  kappa %s  windows %d" % (f3(m["accuracy"]), f3(m["macro_f1"]), f3(m["kappa"]), m["n"]))
    lines.append("macro-F1 averaged over %d of %d classes" % (m["macro_n"], m["classes"]))
    out = "\n".join(lines) + "\n"
    loud = [f for f in findings if f.severity != "info"]
    quiet = len(findings) - len(loud)
    if loud or quiet:
        out += "\nfindings\n" + findings_text(loud)
        if quiet:
            out += "%d info note(s) (WIN001/WIN002); run the check command to list them\n" % quiet
    return out


def csv_text(m):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    labels = m["labels"]
    w.writerow(["true", "precision", "recall", "f1", "support"] + ["pred_" + x for x in labels])
    for c in labels:
        p = m["per_class"][c]
        w.writerow([c, f3(p["precision"]), f3(p["recall"]), f3(p["f1"]), p["support"]] + [m["cm"][c][x] for x in labels])
    return buf.getvalue()


def json_text(m, findings=()):
    d = dict(m)
    d["findings"] = findings_json(findings)
    return json.dumps(d, indent=2) + "\n"
