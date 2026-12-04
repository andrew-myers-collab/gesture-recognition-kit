import unittest

from gesture_kit import metrics, report

TRUE = list("AAABBC")
PRED = list("AABBCC")


class Metrics(unittest.TestCase):
    def setUp(self):
        self.m = metrics.compute(TRUE, PRED)

    def test_accuracy_kappa_macro(self):
        self.assertAlmostEqual(self.m["accuracy"], 0.6667, places=4)
        self.assertAlmostEqual(self.m["macro_f1"], 0.6556, places=4)
        self.assertAlmostEqual(self.m["kappa"], 0.5, places=4)
        self.assertEqual(self.m["n"], 6)

    def test_precision(self):
        p = self.m["per_class"]
        self.assertEqual([p[c]["precision"] for c in "ABC"], [1.0, 0.5, 0.5])

    def test_recall(self):
        r = self.m["per_class"]
        self.assertAlmostEqual(r["A"]["recall"], 0.6667, places=4)
        self.assertEqual((r["B"]["recall"], r["C"]["recall"]), (0.5, 1.0))

    def test_text_report(self):
        t = report.text(self.m)
        self.assertIn("accuracy 0.667  macro-F1 0.656  kappa 0.500  windows 6", t)
        self.assertIn("A       prec 1.000  rec 0.667  f1 0.800  support 3", t)
        self.assertIn("total", t)

    def test_zero_column_is_na(self):
        m = metrics.compute(["A", "B"], ["A", "A"])
        self.assertIsNone(m["per_class"]["B"]["precision"])
        self.assertIsNone(m["per_class"]["B"]["f1"])
        self.assertEqual(m["macro_n"], 1)  # only A defined
        self.assertIn("prec n/a", report.text(m))
        self.assertIsNone(metrics.compute(["A", "A"], ["A", "A"])["kappa"])  # p_e = 1


if __name__ == "__main__":
    unittest.main()
