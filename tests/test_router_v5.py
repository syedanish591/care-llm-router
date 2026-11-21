"""Tests for the v5 held-out calibration protocol (action plan P1.3). No Ollama or Groq needed.
Run from the project folder after `python3 -m care_router.train_v5`:   python3 -m unittest tests.test_router_v5 -v
The artifact folder defaults to <project>/artifacts_v5 (override with CARE_ARTIFACTS_V5)."""
import json
import os
import unittest

import joblib
import numpy as np
import pandas as pd

from care_collect.paths import DATA_DIR, ROOT
from care_router import CareRouter
from care_router.certify import cp_upper, certify_v5b, fixed_sequence, grid_pairs
from care_router.train import ALPHAS, DELTA, comp_vec
from care_router.train_v5 import qhash
from tests.test_router import FakeLarge, FakeSmall, MCQ

V5 = os.environ.get("CARE_ARTIFACTS_V5", os.path.join(ROOT, "artifacts_v5"))
HAVE = os.path.exists(os.path.join(V5, "care_model.joblib"))


class TestCertifyUnit(unittest.TestCase):
    def setUp(self):
        r = np.random.RandomState(0)
        self.trs = r.rand(800); self.trw = (r.rand(800) < 0.3 * self.trs).astype(int)

    def test_all_wrong_certifies_nothing(self):
        s = np.random.RandomState(2).rand(500)
        for alpha in ALPHAS:
            self.assertIsNone(certify_v5b(s, np.ones(500, int), self.trs, self.trw, alpha, 0.05)["threshold"])

    def test_stops_at_first_failure(self):
        s = np.r_[np.full(100, 0.05), np.full(100, 0.15), np.full(100, 0.25)]
        w = np.r_[np.zeros(100), np.ones(100), np.zeros(100)].astype(int)
        self.assertEqual(fixed_sequence(s, w, [0.1, 0.2, 0.3], 0.10, 0.05)[0], 0.1)

    def test_grid_ignores_calibration_scores_and_labels(self):
        s1, s2 = np.random.RandomState(4).rand(400), np.random.RandomState(5).rand(400)
        w1, w2 = np.zeros(400, int), np.ones(400, int)
        g1 = certify_v5b(s1, w1, self.trs, self.trw, 0.15, 0.05)["grid"]
        g2 = certify_v5b(s2, w2, self.trs, self.trw, 0.15, 0.05)["grid"]
        self.assertEqual(g1, g2)
        np.testing.assert_allclose(g1, grid_pairs(self.trs, 400)[1])

    def test_bound_at_threshold_within_target(self):
        r = np.random.RandomState(3); s = r.rand(600); w = (r.rand(600) < 0.4 * s).astype(int)
        for alpha in ALPHAS:
            res = certify_v5b(s, w, self.trs, self.trw, alpha, 0.05)
            if res["threshold"] is not None:
                self.assertLessEqual(res["certified_bound"], alpha)


@unittest.skipUnless(HAVE, "artifacts_v5 not trained yet")
class TestV5Artifact(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.art = joblib.load(os.path.join(V5, "care_model.joblib"))
        with open(os.path.join(V5, "care_thresholds.json")) as fh:
            cls.th = json.load(fh)
        d = pd.read_csv(os.path.join(DATA_DIR, "phaseB_unified_fmt.csv"))
        cls.ind = d[d.ood == 0].copy()
        cls.ind["h"] = cls.ind["query"].map(qhash)
        cls.ind["fmtk"] = np.where(cls.ind.format == "mc_letter", "mc", "nonmc")

    def test_version_and_protocol(self):
        self.assertEqual(self.art["version"], "v5"); self.assertEqual(self.th["version"], "v5")
        self.assertEqual(self.th["procedure"], "v5b"); self.assertEqual(self.art["protocol"]["name"], "holdout-v5")

    def test_partitions_disjoint_grouped_and_complete(self):
        trh, cah = set(self.art["split"]["train_hashes"]), set(self.art["split"]["cal_hashes"])
        self.assertFalse(trh & cah)
        self.assertEqual(trh | cah, set(self.ind.h))
        g_tr = set(self.ind[self.ind.h.isin(trh)].group); g_ca = set(self.ind[self.ind.h.isin(cah)].group)
        self.assertFalse(g_tr & g_ca, "a paraphrase group appears in both partitions")

    def test_format_stratified(self):
        cah = set(self.art["split"]["cal_hashes"])
        for f in ("mc", "nonmc"):
            sub = self.ind[self.ind.fmtk == f]
            self.assertAlmostEqual(sub.h.isin(cah).mean(), 0.35, delta=0.02)

    def test_models_and_knn_use_training_part_only(self):
        n_tr = len(self.art["split"]["train_hashes"])
        self.assertEqual(self.art["n_train"], n_tr)
        self.assertEqual(len(self.art["knn"]["train_emb"]), n_tr)
        self.assertEqual(len(self.art["knn"]["train_wrong"]), n_tr)
        for f in ("mc", "nonmc"):
            self.assertEqual(len(self.art["audit"][f]["train_wrong"]), self.art["split"]["n_train"][f])
            self.assertEqual(len(self.art["audit"][f]["cal_wrong"]), self.art["split"]["n_cal"][f])

    def test_thresholds_reproduce_from_audit_and_grid_is_training_only(self):
        for al in self.th["thresholds"]:
            for f in ("mc", "nonmc"):
                e = self.th["thresholds"][al][f]; au = self.art["audit"][f]
                a = -np.inf if e["fast_keep_if_s1_le"] is None else e["fast_keep_if_s1_le"]
                b = np.inf if e["fast_escalate_if_s1_ge"] is None else e["fast_escalate_if_s1_ge"]
                trs = comp_vec(np.array(au["train_o1"]), np.array(au["train_o2"]), a, b)
                cs = comp_vec(np.array(au["cal_s1"]), np.array(au["cal_s2"]), a, b)
                res = certify_v5b(cs, np.array(au["cal_wrong"]), trs, np.array(au["train_wrong"]), float(al), DELTA / 2)
                self.assertEqual(res["threshold"], e["threshold"], (al, f))
                np.testing.assert_allclose(e["grid"], grid_pairs(trs, len(cs))[1])

    def test_certified_bounds_within_target(self):
        for al in self.th["thresholds"]:
            for f in ("mc", "nonmc"):
                e = self.th["thresholds"][al][f]
                if e["threshold"] is None:
                    self.assertTrue(e["skip_small_model"]); continue
                self.assertLessEqual(e["certified_bound"], float(al))
                self.assertAlmostEqual(cp_upper(e["n_wrong_kept_cal"], e["n_kept_cal"], e["delta"]), e["certified_bound"], places=5)

    def test_fast_mode_certified_the_same_way(self):
        au = self.art["audit"]["nonmc"]
        for al, x in self.th["thresholds_fast"].items():
            e = x["nonmc"]
            res = certify_v5b(np.array(au["cal_s1"]), np.array(au["cal_wrong"]), np.array(au["train_o1"]),
                              np.array(au["train_wrong"]), float(al), e["delta"])
            self.assertEqual(res["threshold"], e["threshold"])
            if e["threshold"] is not None:
                self.assertLessEqual(e["certified_bound"], float(al))

    def test_router_loads_v5_and_decides_by_threshold(self):
        r = CareRouter.load(V5, small=FakeSmall(text="B"), large=FakeLarge(answer="B"))
        self.assertEqual(r.version, "v5")
        for t in (0.15, 0.20):
            out = r.route(MCQ, target=t)
            if out["composite"] is not None and out["threshold"] is not None:
                self.assertEqual(out["decision"] == "keep_small", out["composite"] <= out["threshold"])


if __name__ == "__main__":
    unittest.main()
