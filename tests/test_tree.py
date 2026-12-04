import json
import unittest

from gesture_kit import tree


class Tree(unittest.TestCase):
    def test_gini(self):
        self.assertAlmostEqual(tree.gini(["A", "A", "B", "B"]), 0.5)
        self.assertEqual(tree.gini(["A", "A"]), 0.0)

    def test_best_split(self):
        X = [[1, 9], [2, 1], [3, 9], [10, 1], [11, 9], [12, 1]]
        y = ["A", "A", "A", "B", "B", "B"]
        gain, f, thr = tree.best_split(X, y, 1)
        self.assertEqual((f, thr), (0, 6.5))
        self.assertAlmostEqual(gain, 0.5)

    def test_threshold_tie(self):
        X = [[0], [1], [2], [3]]
        y = ["A", "B", "A", "B"]
        gain, f, thr = tree.best_split(X, y, 1)
        self.assertEqual(thr, 0.5)  # 0.5 and 2.5 tie; lowest wins

    def test_feature_tie(self):
        X = [[0, 0], [1, 1]]
        _, f, _ = tree.best_split(X, ["A", "B"], 1)
        self.assertEqual(f, 0)

    def test_max_depth_stop(self):
        X = [[i] for i in range(8)]
        y = ["A", "B"] * 4
        self.assertEqual(tree.build(X, y, 0, 1), {"leaf": "A", "n": 8})
        root = tree.build(X, y, 1, 1)
        self.assertIn("leaf", root["left"])
        self.assertIn("leaf", root["right"])

    def test_min_leaf_stop(self):
        X = [[0], [1], [2], [3]]
        y = ["A", "A", "B", "B"]
        self.assertIn("f", tree.build(X, y, 6, 2))  # n = 2 x 2, may split
        self.assertEqual(tree.build(X, y, 6, 3), {"leaf": "A", "n": 4})  # n < 2 x 3

    def test_json_round_trip(self):
        X = [[i, (i * 7) % 5] for i in range(20)]
        y = ["A" if i < 8 else "B" if i < 14 else "C" for i in range(20)]
        root = tree.build(X, y, 4, 1)
        back = json.loads(json.dumps(root))
        self.assertEqual(back, root)
        for x in X:
            self.assertEqual(tree.predict(back, x), tree.predict(root, x))
            self.assertEqual(tree.predict(root, x), y[X.index(x)])


if __name__ == "__main__":
    unittest.main()
