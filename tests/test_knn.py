import unittest

from gesture_kit import knn, scale


class Knn(unittest.TestCase):
    def test_toy(self):
        X = [[0, 0], [0, 1], [1, 0], [5, 5], [5, 6], [6, 5]]
        y = ["A", "A", "A", "B", "B", "B"]
        self.assertEqual(knn.predict(X, y, 3, [0.5, 0.5]), "A")
        self.assertEqual(knn.predict(X, y, 3, [5.2, 5.2]), "B")

    def test_tie_by_distance_sum(self):
        X = [[0], [1], [4], [5]]
        y = ["A", "A", "B", "B"]
        # k=4 gives 2:2. Query 1.8: A sum 1.8+0.8=2.6, B sum 2.2+3.2=5.4
        self.assertEqual(knn.predict(X, y, 4, [1.8]), "A")
        self.assertEqual(knn.predict(X, y, 4, [3.9]), "B")

    def test_tie_by_name(self):
        X = [[-1], [1]]
        self.assertEqual(knn.predict(X, ["B", "A"], 2, [0]), "A")

    def test_equal_distance_by_index(self):
        X = [[-1], [1], [3]]
        y = ["B", "A", "A"]
        # k=1: -1 and 1 are both at distance 1 from 0; index 0 wins -> B
        self.assertEqual(knn.predict(X, y, 1, [0]), "B")

    def test_scaling_uses_train_stats_only(self):
        train = [[0.0, 10.0], [2.0, 30.0]]
        mean, std = scale.fit(train)
        self.assertEqual(mean, [1.0, 20.0])
        self.assertEqual(std, [1.0, 10.0])
        self.assertEqual(scale.apply([100.0, 20.0], mean, std), [99.0, 0.0])  # test value does not change the stats
        _, std0 = scale.fit([[5.0], [5.0]])
        self.assertEqual(std0, [1.0])  # std 0 -> 1


if __name__ == "__main__":
    unittest.main()
