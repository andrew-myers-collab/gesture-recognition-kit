import unittest

from gesture_kit.io import Row, Trace
from gesture_kit.windows import make_windows


def trace(labels):
    rows = [Row(i + 1, "S01", (i + 1) * 0.02, 0.0, 0.0, 9.8, lab) for i, lab in enumerate(labels)]
    return Trace("T", "T.csv", rows)


class Windows(unittest.TestCase):
    def test_count_1500(self):
        w, dropped, tail = make_windows(trace(["WALK"] * 1500), 128, 64)
        self.assertEqual((len(w), dropped, tail), (22, 0, 28))
        self.assertAlmostEqual(w[1].start_s, 65 * 0.02)

    def test_purity_drop(self):
        labs = ["WALK"] * 70 + ["RUN"] * 30  # 70 percent
        w, dropped, _ = make_windows(trace(labs), 100, 100, purity=0.8)
        self.assertEqual((len(w), dropped), (0, 1))
        w, dropped, _ = make_windows(trace(labs), 100, 100, purity=0.7)
        self.assertEqual((len(w), dropped), (1, 0))
        self.assertEqual(w[0].label, "WALK")

    def test_label_tie(self):
        w, _, _ = make_windows(trace(["WALK"] * 5 + ["RUN"] * 5), 10, 10, purity=0.5)
        self.assertEqual(w[0].label, "RUN")  # sorted-first
        w, dropped, _ = make_windows(trace(["WALK"] * 5 + ["RUN"] * 5), 10, 10, purity=0.8)
        self.assertEqual((len(w), dropped), (0, 1))

    def test_hop_equals_window(self):
        w, _, tail = make_windows(trace(["WALK"] * 300), 128, 128)
        self.assertEqual((len(w), tail), (2, 44))

    def test_window_longer_than_trace(self):
        w, dropped, tail = make_windows(trace(["WALK"] * 50), 128, 64)
        self.assertEqual((w, dropped, tail), ([], 0, 50))


if __name__ == "__main__":
    unittest.main()
