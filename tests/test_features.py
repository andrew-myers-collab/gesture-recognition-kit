import math
import unittest

from gesture_kit import features as F

N = 128
G = 9.80665


class Features(unittest.TestCase):
    def test_names_order(self):
        self.assertEqual(len(F.NAMES), 22)
        self.assertEqual(F.NAMES[:4], ["ax_mean", "ax_std", "ax_min", "ax_max"])
        self.assertEqual(F.NAMES[12:16], ["m_mean", "m_std", "m_min", "m_max"])
        self.assertEqual(F.NAMES[16:], ["sma", "m_energy", "m_mcr", "m_domfreq", "m_dompow", "corr_xz"])

    def test_constant_window(self):
        v = dict(zip(F.NAMES, F.compute([0.0] * N, [0.0] * N, [G] * N)))
        self.assertAlmostEqual(v["m_mean"], G, places=12)
        self.assertEqual(v["m_std"], 0.0)
        self.assertEqual(v["m_mcr"], 0.0)
        self.assertEqual(v["m_domfreq"], 0.0)
        self.assertEqual(v["m_dompow"], 0.0)

    def test_population_std(self):
        ax = [1.0, 3.0] * 64
        v = dict(zip(F.NAMES, F.compute(ax, [0.0] * N, [G] * N)))
        self.assertAlmostEqual(v["ax_std"], 1.0)  # population: sqrt(1), not sqrt(128/127)
        self.assertAlmostEqual(v["ax_mean"], 2.0)

    def test_mcr_square_wave(self):
        az = [G + (1 if (i // 4) % 2 == 0 else -1) for i in range(N)]  # flips every 4 samples
        v = dict(zip(F.NAMES, F.compute([0.0] * N, [0.0] * N, az)))
        self.assertAlmostEqual(v["m_mcr"], 31 / 127)

    def test_domfreq(self):
        az = [G + 2 * math.sin(2 * math.pi * 2 * i / 50) for i in range(N)]
        v = dict(zip(F.NAMES, F.compute([0.0] * N, [0.0] * N, az, 50)))
        self.assertAlmostEqual(v["m_domfreq"], 1.953125)
        self.assertGreater(v["m_dompow"], 0)

    def test_dominant_tie_lowest_k(self):
        # two tones with equal power at k=3 and k=9; the lowest k wins
        d = [math.cos(2 * math.pi * 3 * i / N) + math.cos(2 * math.pi * 9 * i / N) for i in range(N)]
        f, p = F.dominant(d, 50)
        self.assertAlmostEqual(f, 3 * 50 / N)

    def test_sma(self):
        v = dict(zip(F.NAMES, F.compute([1.0] * N, [-2.0] * N, [3.0] * N)))
        self.assertAlmostEqual(v["sma"], 6.0)

    def test_corr_zero_when_std_zero(self):
        v = dict(zip(F.NAMES, F.compute([1.0] * N, [0.0] * N, [G + (i % 2) for i in range(N)])))
        self.assertEqual(v["corr_xz"], 0.0)
        z = [G + math.sin(i) for i in range(N)]
        v = dict(zip(F.NAMES, F.compute(z, [0.0] * N, z)))
        self.assertAlmostEqual(v["corr_xz"], 1.0)


if __name__ == "__main__":
    unittest.main()
