"""Tests for drift monitoring and audit analysis.  python3 -m unittest tests.test_monitor -v"""
import unittest

import numpy as np

from care_router.monitor import audit_report, drift_report, psi

REF = {"reference": {f: {"risk_stage1_deciles": list(np.linspace(0, 1, 11)), "knn_sim_top_deciles": list(np.linspace(0.4, 1.0, 11)),
                         "share_of_traffic": 0.5} for f in ("mc", "nonmc")}}


def recs(n, f, risk, sim, novel=0.0, seed=0):
    r = np.random.RandomState(seed)
    return [{"format": f, "risk_stage1": float(risk(r)), "similarity": float(sim(r)), "novel_query": bool(r.rand() < novel),
             "decision": "keep_small"} for _ in range(n)]


class TestMonitor(unittest.TestCase):
    def test_psi_zero_for_matching_distribution(self):
        v = np.random.RandomState(1).uniform(0, 1, 5000)
        self.assertLess(psi(list(np.linspace(0, 1, 11)), v), 0.01)
        self.assertGreater(psi(list(np.linspace(0, 1, 11)), np.random.RandomState(2).uniform(0.6, 1, 5000)), 0.5)

    def test_drift_ok_vs_alert(self):
        same = recs(300, "mc", lambda r: r.uniform(0, 1), lambda r: r.uniform(0.4, 1.0), novel=0.01)
        self.assertEqual(drift_report(same, REF)["formats"]["mc"]["status"], "ok")
        shifted = recs(300, "nonmc", lambda r: r.uniform(0.5, 1), lambda r: r.uniform(0.2, 0.5), novel=0.3)
        rep = drift_report(shifted, REF)
        self.assertEqual(rep["formats"]["nonmc"]["status"], "alert")
        self.assertEqual(rep["status"], "alert")

    def test_audit_suggests_stricter_threshold(self):
        r = np.random.RandomState(3)
        audits = []
        for _ in range(400):                                   # kept answers: error rises with the score, overall ~22%
            sc = r.uniform(0, 0.6)
            audits.append({"format": "nonmc", "target": 0.15, "fast_mode": False, "composite": sc, "proxy_wrong": int(r.rand() < sc * 0.75)})
        g = audit_report(audits, {})["groups"][0]
        self.assertFalse(g["within_target"])
        self.assertIsNotNone(g["suggested_threshold"])
        self.assertLess(g["suggested_threshold"], 0.6)

    def test_audit_within_target(self):
        audits = [{"format": "mc", "target": 0.2, "fast_mode": False, "composite": 0.1, "proxy_wrong": int(i % 20 == 0)} for i in range(200)]
        self.assertTrue(audit_report(audits, {})["groups"][0]["within_target"])


if __name__ == "__main__":
    unittest.main()
