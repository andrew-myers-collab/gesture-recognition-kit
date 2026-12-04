"""Command line: check, features, train, predict, evaluate."""
import argparse
import csv
import io
import json
import sys

from . import features as feat
from . import knn, metrics, report, scale, tree
from .checks import Finding, check_traces, has_error
from .io import load_traces
from .windows import make_windows


class Usage(Exception):
    pass


def _common(p, defaults=True):
    d = (lambda v: v) if defaults else (lambda v: None)
    p.add_argument("--rate", type=float, default=d(50.0), help="sample rate in Hz (default 50)")
    p.add_argument("--window", type=int, default=d(128), help="window length in samples (default 128)")
    p.add_argument("--hop", type=int, default=d(64), help="hop in samples (default 64)")
    p.add_argument("--purity", type=float, default=d(0.8), help="minimum label share per window (default 0.8)")


def _parser():
    ap = argparse.ArgumentParser(prog="gesture_kit", description="Accelerometer gesture classifiers, standard library only.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("check", help="check raw traces")
    p.add_argument("--traces", required=True)
    p.add_argument("--range-g", type=float, default=16.0)
    p.add_argument("--format", choices=["text", "json"], default="text")
    _common(p)

    p = sub.add_parser("features", help="write one feature row per window")
    p.add_argument("--traces", required=True)
    p.add_argument("--out")
    _common(p)

    p = sub.add_parser("train", help="train a model and save it as JSON")
    p.add_argument("--traces", required=True)
    p.add_argument("--model", choices=["knn", "tree"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--train-subjects")
    _model_opts(p)
    _common(p)

    p = sub.add_parser("predict", help="predict a label per window")
    p.add_argument("--traces", required=True)
    p.add_argument("--model-file", required=True)
    p.add_argument("--format", choices=["text", "csv", "json"], default="text")
    _common(p, defaults=False)

    p = sub.add_parser("evaluate", help="train on other subjects, test on held-out subjects")
    p.add_argument("--traces", required=True)
    p.add_argument("--model", choices=["knn", "tree"], required=True)
    p.add_argument("--test-subjects", required=True)
    p.add_argument("--train-subjects", help="default: all subjects not in the test set")
    p.add_argument("--format", choices=["text", "csv", "json"], default="text")
    p.add_argument("--out")
    _model_opts(p)
    _common(p)
    return ap


def _model_opts(p):
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--max-depth", type=int, default=6)
    p.add_argument("--min-leaf", type=int, default=2)


def _split(text):
    return [s.strip() for s in text.split(",") if s.strip()]


def _validate(a):
    if a.rate <= 0 or a.window < 2 or a.hop < 1 or not 0 < a.purity <= 1:
        raise Usage("bad --rate, --window, --hop, or --purity")
    if getattr(a, "k", 1) < 1 or getattr(a, "max_depth", 0) < 0 or getattr(a, "min_leaf", 1) < 1:
        raise Usage("bad --k, --max-depth, or --min-leaf")


def build_windows(traces, a):
    """Return (windows, WIN001/WIN002 findings). Each window is (Window, feature list)."""
    out, info = [], []
    for t in traces:
        wins, dropped, tail = make_windows(t, a.window, a.hop, a.purity)
        if dropped:
            info.append(Finding("WIN001", "info", t.name, "%d window(s) dropped for purity < %g" % (dropped, a.purity)))
        if tail:
            info.append(Finding("WIN002", "info", t.name, "%d tail sample(s) dropped" % tail))
        out += [(w, feat.compute(w.ax, w.ay, w.az, a.rate)) for w in wins]
    return out, info


def _emit(text, path=None):
    if path:
        with open(path, "w", newline="\n", encoding="utf-8") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


def build_model(kind, X, y, a):
    mean, std = scale.fit(X)
    Xs = [scale.apply(x, mean, std) for x in X]
    params = {"rate": a.rate, "window": a.window, "hop": a.hop, "purity": a.purity}
    model = {"kind": kind, "feature_names": feat.NAMES, "scale": {"mean": mean, "std": std}}
    if kind == "knn":
        model["k"] = a.k
        model["train"] = [{"x": x, "y": lab} for x, lab in zip(Xs, y)]
    else:
        params.update({"max_depth": a.max_depth, "min_leaf": a.min_leaf})
        model["root"] = tree.build(Xs, y, a.max_depth, a.min_leaf)
    model["params"] = params
    return model


def predict_model(model, x):
    xs = scale.apply(x, model["scale"]["mean"], model["scale"]["std"])
    if model["kind"] == "knn":
        tr = model["train"]
        return knn.predict([t["x"] for t in tr], [t["y"] for t in tr], model["k"], xs)
    return tree.predict(model["root"], xs)


def model_findings(model, X, y, a):
    """MDL001: a class has too few training windows."""
    need = a.k if model["kind"] == "knn" else 2 * a.min_leaf
    out = []
    for lab in sorted(set(y)):
        n = y.count(lab)
        if n < need:
            out.append(Finding("MDL001", "warning", "-", "class %s has %d training window(s), fewer than %d" % (lab, n, need)))
    return out


def _check_model(model):
    names = model.get("feature_names") if isinstance(model, dict) else None
    ok = isinstance(model, dict) and model.get("kind") in ("knn", "tree") and names == feat.NAMES \
        and "scale" in model and ("train" in model if model.get("kind") == "knn" else "root" in model)
    if not ok:
        return [Finding("MDL003", "error", "-", "model file kind or feature names do not match this version")]
    return []


def _prep(a):
    _validate(a)
    traces = load_traces(a.traces)
    findings = check_traces(traces, a.rate, getattr(a, "range_g", 16.0))
    wins, info = build_windows(traces, a)
    return traces, findings + info, wins


def cmd_check(a):
    traces = load_traces(a.traces)
    _validate(a)
    findings = check_traces(traces, a.rate, a.range_g)
    findings += build_windows(traces, a)[1]
    if a.format == "json":
        _emit(json.dumps(report.findings_json(findings), indent=2) + "\n")
    else:
        _emit(report.findings_text(findings) or "no findings\n")
    return 1 if has_error(findings) else 0


def cmd_features(a):
    _, findings, wins = _prep(a)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["trace", "subject", "start_s", "label"] + feat.NAMES)
    for win, x in wins:
        w.writerow([win.trace, win.subject, repr(win.start_s), win.label] + [repr(v) for v in x])
    _emit(buf.getvalue(), a.out)
    sys.stderr.write(report.findings_text([f for f in findings if f.severity != "info"]))
    return 1 if has_error(findings) else 0


def cmd_train(a):
    _, findings, wins = _prep(a)
    subs = _split(a.train_subjects) if a.train_subjects else None
    use = [(w, x) for w, x in wins if subs is None or w.subject in subs]
    if not use:
        raise Usage("no training windows")
    X, y = [x for _, x in use], [w.label for w, _ in use]
    model = build_model(a.model, X, y, a)
    findings += model_findings(model, X, y, a)
    with open(a.out, "w", newline="\n", encoding="utf-8") as fh:
        json.dump(model, fh)
    sys.stdout.write("trained %s on %d windows -> %s\n" % (a.model, len(y), a.out))
    sys.stdout.write(report.findings_text([f for f in findings if f.severity != "info"]))
    return 1 if has_error(findings) else 0


def cmd_predict(a):
    with open(a.model_file, encoding="utf-8") as fh:
        model = json.load(fh)
    bad = _check_model(model)
    if bad:
        sys.stdout.write(report.findings_text(bad))
        return 1
    p = model["params"]
    for k in ("rate", "window", "hop", "purity"):
        if getattr(a, k) is None:
            setattr(a, k, p[k])
    _validate(a)
    traces = load_traces(a.traces)
    wins, _ = build_windows(traces, a)
    rows = [(w.trace, w.start_s, predict_model(model, x)) for w, x in wins]
    if a.format == "json":
        _emit(json.dumps([{"trace": t, "start_s": s, "predicted": lab} for t, s, lab in rows], indent=2) + "\n")
    elif a.format == "csv":
        _emit("trace,start_s,predicted\n" + "".join("%s,%.3f,%s\n" % r for r in rows))
    else:
        _emit("".join("%s %.3f %s\n" % r for r in rows))
    return 0


def cmd_evaluate(a):
    _, findings, wins = _prep(a)
    test = _split(a.test_subjects)
    have = {w.subject for w, _ in wins}
    missing = [s for s in test if s not in have]
    if missing:
        raise Usage("no windows for test subject(s): " + ",".join(missing))
    train = _split(a.train_subjects) if a.train_subjects else sorted(have - set(test))
    both = sorted(set(train) & set(test))
    if both:
        findings.append(Finding("MDL002", "error", "-", "subject(s) in both train and test sets: " + ",".join(both)))
    tr = [(w, x) for w, x in wins if w.subject in train]
    te = [(w, x) for w, x in wins if w.subject in test]
    if not tr:
        raise Usage("no training windows")
    X, y = [x for _, x in tr], [w.label for w, _ in tr]
    model = build_model(a.model, X, y, a)
    findings += model_findings(model, X, y, a)
    pred = [predict_model(model, x) for _, x in te]
    m = metrics.compute([w.label for w, _ in te], pred)
    if a.format == "json":
        _emit(report.json_text(m, findings), a.out)
    elif a.format == "csv":
        _emit(report.csv_text(m), a.out)
        sys.stderr.write(report.findings_text([f for f in findings if f.severity != "info"]))
    else:
        _emit(report.text(m, findings), a.out)
    return 1 if has_error(findings) else 0


def main(argv=None):
    a = _parser().parse_args(argv)
    try:
        return {"check": cmd_check, "features": cmd_features, "train": cmd_train,
                "predict": cmd_predict, "evaluate": cmd_evaluate}[a.cmd](a)
    except (Usage, OSError, ValueError, KeyError) as e:
        sys.stderr.write("error: %s\n" % e)
        return 2
