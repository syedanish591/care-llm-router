"""Unit tests for the v5 certification procedures (python3 -m unittest test_ltt -v)."""
import unittest
import numpy as np
import cert


class TestCertify(unittest.TestCase):
    def setUp(self):
        r = np.random.RandomState(0)
        self.trs = r.rand(800); self.trw = (r.rand(800) < 0.3 * self.trs).astype(int)

    def test_all_correct_gives_loosest_threshold(self):
        s = np.random.RandomState(1).rand(500); w = np.zeros(500, int)
        for m in ('v5a', 'v5c'):
            lam = cert.certify(m, s, w, 0.10, 0.05, self.trs, self.trw)
            self.assertAlmostEqual(lam, np.quantile(self.trs, 1.0))

    def test_all_wrong_gives_none(self):
        s = np.random.RandomState(2).rand(500); w = np.ones(500, int)
        for m in cert.METHS:
            self.assertEqual(cert.certify(m, s, w, 0.20, 0.05, self.trs, self.trw), -np.inf)

    def test_stops_at_first_failure(self):
        grid = np.array([0.1, 0.2, 0.3]); s = np.r_[np.full(100, 0.05), np.full(100, 0.15), np.full(100, 0.25)]
        w = np.r_[np.zeros(100), np.ones(100), np.zeros(100)].astype(int)       # middle block all wrong
        self.assertEqual(cert.seq(s, w, grid, 0.10, 0.05), 0.1)                 # never reaches 0.3 although it would pass alone

    def test_grid_ignores_calibration_data(self):
        lv1, g1 = cert.grid_pairs(self.trs, 400); lv2, g2 = cert.grid_pairs(self.trs, 400)
        np.testing.assert_array_equal(g1, g2)
        self.assertTrue((lv1 * 400 >= cert.MIN_EXP_KEEP).all())

    def test_threshold_monotone_in_target(self):
        r = np.random.RandomState(3); s = r.rand(600); w = (r.rand(600) < 0.4 * s).astype(int)
        for m in ('v5a', 'v5c'):
            lams = [cert.certify(m, s, w, a, 0.05, self.trs, self.trw) for a in (0.10, 0.15, 0.20)]
            self.assertTrue(all(x <= y for x, y in zip(lams, lams[1:])), (m, lams))


if __name__ == '__main__':
    unittest.main()
