import contextlib
import io
import json
import os
import unittest

from gesture_kit.cli import main
from tests.util import tmpdir
from tools import gen_samples

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRACES = os.path.join(ROOT, "samples", "traces")
DEFECTS = os.path.join(ROOT, "samples", "defects", "traces")


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = main(list(argv))
        except SystemExit as e:
            rc = e.code
    return rc, out.getvalue(), err.getvalue()


def evaluate_json(model):
    rc, out, _ = run("evaluate", "--traces", TRACES, "--model", model, "--test-subjects", "S05,S06", "--format", "json")
    return rc, json.loads(out)


class Cli(unittest.TestCase):
    def test_evaluate_exit_0(self):
        rc, out, _ = run("evaluate", "--traces", TRACES, "--model", "tree", "--test-subjects", "S05,S06")
        self.assertEqual(rc, 0)
        self.assertIn("macro-F1", out)
        self.assertIn("support", out)

    def test_mdl002_exit_1(self):
        rc, out, _ = run("evaluate", "--traces", TRACES, "--model", "knn", "--test-subjects", "S05",
                         "--train-subjects", "S04,S05")
        self.assertEqual(rc, 1)
        self.assertIn("MDL002", out)

    def test_check_defects_exit_1(self):
        rc, out, _ = run("check", "--traces", DEFECTS)
        self.assertEqual(rc, 1)
        for c in ("TRC001", "TRC002", "TRC003", "TRC004", "TRC005", "TRC006"):
            self.assertIn(c, out)

    def test_csv_header(self):
        rc, out, _ = run("evaluate", "--traces", TRACES, "--model", "tree", "--test-subjects", "S06", "--format", "csv")
        self.assertEqual(rc, 0)
        self.assertEqual(out.splitlines()[0], "true,precision,recall,f1,support,pred_RUN,pred_SHAKE,pred_STILL,pred_WALK")

    def test_demo_macro_f1_tree(self):
        rc, m = evaluate_json("tree")
        self.assertEqual(rc, 0)
        self.assertGreaterEqual(m["macro_f1"], 0.90)
        self.assertEqual(len(m["labels"]), 4)

    def test_demo_macro_f1_knn(self):
        rc, m = evaluate_json("knn")
        self.assertEqual(rc, 0)
        self.assertGreaterEqual(m["macro_f1"], 0.90)

    def test_check_clean_exit_0(self):
        self.assertEqual(run("check", "--traces", TRACES)[0], 0)

    def test_usage_errors_exit_2(self):
        self.assertEqual(run("check", "--traces", os.path.join(ROOT, "nope"))[0], 2)
        self.assertEqual(run("evaluate", "--traces", TRACES, "--model", "knn", "--test-subjects", "S99")[0], 2)
        self.assertEqual(run("check", "--traces", TRACES, "--window", "1")[0], 2)

    def test_train_predict_round_trip(self):
        with tmpdir() as d:
            for kind in ("knn", "tree"):
                mf = os.path.join(d, kind + ".json")
                rc, _, _ = run("train", "--traces", TRACES, "--model", kind, "--out", mf, "--train-subjects", "S01,S02,S03")
                self.assertEqual(rc, 0)
                rc, out, _ = run("predict", "--traces", os.path.join(TRACES, "DEMO-T002.csv"), "--model-file", mf)
                self.assertEqual(rc, 0)
                self.assertEqual(len(out.splitlines()), 22)
                self.assertTrue(all(line.endswith(" WALK") for line in out.splitlines()))

    def test_predict_bad_model_mdl003(self):
        with tmpdir() as d:
            mf = os.path.join(d, "bad.json")
            with open(mf, "w") as fh:
                json.dump({"kind": "svm", "feature_names": []}, fh)
            rc, out, _ = run("predict", "--traces", TRACES, "--model-file", mf)
            self.assertEqual(rc, 1)
            self.assertIn("MDL003", out)

    def test_features_csv(self):
        with tmpdir() as d:
            out = os.path.join(d, "f.csv")
            rc, _, _ = run("features", "--traces", os.path.join(TRACES, "DEMO-T001.csv"), "--out", out)
            with open(out) as fh:
                lines = fh.read().splitlines()
            self.assertEqual(rc, 0)
            self.assertEqual(len(lines), 23)
            self.assertEqual(len(lines[0].split(",")), 26)

    def test_samples_regenerate_identically(self):
        with tmpdir() as d:
            gen_samples.generate(d)
            count = 0
            for sub, _, files in os.walk(d):
                for f in files:
                    count += 1
                    new = os.path.join(sub, f)
                    old = os.path.join(ROOT, "samples", os.path.relpath(new, d))
                    with open(new, newline="") as fa, open(old, newline="") as fb:
                        self.assertEqual(fa.read().replace("\r\n", "\n"), fb.read().replace("\r\n", "\n"), old)
            self.assertEqual(count, 25 + 6)


if __name__ == "__main__":
    unittest.main()
