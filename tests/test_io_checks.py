import os
import unittest

from gesture_kit.checks import check_trace, check_traces, has_error
from gesture_kit.io import load_traces, read_trace
from tests.util import good_rows, tmpdir, write_trace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def codes(findings):
    return {f.code for f in findings}


def trace_from(rows, **kw):
    with tmpdir() as d:
        p = write_trace(d, "DEMO-X", rows, **kw)
        return read_trace(p)


class IoChecks(unittest.TestCase):
    def test_csv_read(self):
        t = trace_from(good_rows(5))
        self.assertEqual(len(t.rows), 5)
        self.assertEqual(t.name, "DEMO-X")
        self.assertEqual(t.subject, "S01")
        self.assertAlmostEqual(t.rows[0].t, 0.02)

    def test_bad_header(self):
        with tmpdir() as d:
            p = write_trace(d, "X", good_rows(3), header="a,b,c\n")
            with self.assertRaises(ValueError):
                read_trace(p)

    def test_trc001(self):
        rows = good_rows(10)
        rows[5] = ("0.020",) + rows[5][1:]
        f = check_trace(trace_from(rows))
        self.assertIn("TRC001", codes(f))
        self.assertIn("row 6", [x for x in f if x.code == "TRC001"][0].message)

    def test_trc002(self):
        rows = good_rows(10)
        rows = rows[:5] + [("%.3f" % (float(r[0]) + 0.5),) + r[1:] for r in rows[5:]]
        f = [x for x in check_trace(trace_from(rows)) if x.code == "TRC002"]
        self.assertEqual(len(f), 1)
        self.assertIn("0.520", f[0].message)
        self.assertEqual(f[0].severity, "warning")

    def test_trc003(self):
        rows = good_rows(10)
        rows[3] = (rows[3][0], 0.0, "", 9.8, "WALK")
        rows[4] = (rows[4][0], "nan", 0.0, 9.8, "WALK")
        f = check_trace(trace_from(rows))
        self.assertIn("TRC003", codes(f))
        self.assertTrue(has_error(f))

    def test_trc004(self):
        rows = good_rows(10)
        for i in (2, 3, 4):
            rows[i] = (rows[i][0], 157.0, 0.0, 9.8, "WALK")
        self.assertIn("TRC004", codes(check_trace(trace_from(rows))))
        rows[4] = (rows[4][0], 1.0, 0.0, 9.8, "WALK")  # run of 2 only
        self.assertNotIn("TRC004", codes(check_trace(trace_from(rows))))

    def test_trc005(self):
        rows = good_rows(5)
        rows[1] = rows[1][:4] + ("JOG",)
        self.assertIn("TRC005", codes(check_trace(trace_from(rows))))

    def test_trc006(self):
        with tmpdir() as d:
            p = write_trace(d, "X", good_rows(4))
            text = open(p).read().split("\n")
            text[3] = text[3].replace(",S01,", ",S02,")
            open(p, "w").write("\n".join(text))
            self.assertIn("TRC006", codes(check_trace(read_trace(p))))

    def test_clean_samples(self):
        traces = load_traces(os.path.join(ROOT, "samples", "traces"))
        self.assertEqual(len(traces), 25)
        self.assertEqual(check_traces(traces), [])


if __name__ == "__main__":
    unittest.main()
