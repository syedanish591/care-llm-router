"""Tests for the v5-frozen pipeline (Protocol rev 2, Revision record D). No Ollama or Groq needed.
    python3 -m unittest tests.test_frozen -v"""
import importlib.util
import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research", "7_dev_study"))
sys.path.insert(0, os.path.join(ROOT, "research", "6_frozen"))

from care_router import pipeline as P  # noqa: E402
from care_router.certify import certify_v5b, certify_v5c, cp_upper, n_effective  # noqa: E402


def _cert_module():
    spec = importlib.util.spec_from_file_location("cert", os.path.join(ROOT, "research", "5_v5", "cert.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


class TestCertify(unittest.TestCase):
    def test_v5c_and_v5b_equal_validated_research_code(self):
        c = _cert_module(); r = np.random.RandomState(1); bad = 0
        for t in range(1500):
            n = r.randint(40, 500); s = r.rand(n); w = (r.rand(n) < r.rand() * s).astype(int)
            trs = r.rand(700); trw = (r.rand(700) < 0.3 * trs).astype(int); al = (0.10, 0.15, 0.20)[t % 3]
            norm = lambda x: -np.inf if x is None else x
            bad += norm(certify_v5b(s, w, trs, trw, al, 0.05)["threshold"]) != c.certify("v5b", s, w, al, 0.05, trs, trw)
            bad += norm(certify_v5c(s, w, trs, trw, al, 0.05)["threshold"]) != c.certify("v5c", s, w, al, 0.05, trs, trw)
        self.assertEqual(bad, 0)

    def test_n_eff(self):
        self.assertEqual(n_effective(2000, 48 / 999), 1903)
        self.assertEqual(n_effective(1000, 6 / 1682), 996)

    def test_grid_uses_n_grid_not_calibration_count(self):
        r = np.random.RandomState(2); trs = r.rand(800); trw = (r.rand(800) < 0.2 * trs).astype(int)
        s = r.rand(300); w = np.zeros(300, int)
        a = certify_v5b(s, w, trs, trw, 0.15, 0.05, n_grid=1000); b = certify_v5b(s[:100], w[:100], trs, trw, 0.15, 0.05, n_grid=1000)
        self.assertEqual(a["grid"], b["grid"]); self.assertEqual(a["start_index"], b["start_index"])

    def test_bound_within_target(self):
        r = np.random.RandomState(3)
        for al in P.ALPHAS:
            s = r.rand(600); w = (r.rand(600) < 0.4 * s).astype(int); trs = r.rand(800); trw = (r.rand(800) < 0.4 * trs).astype(int)
            for fn in (certify_v5b, certify_v5c):
                res = fn(s, w, trs, trw, al, 0.05)
                if res["threshold"] is not None:
                    self.assertLessEqual(res["certified_bound"], al)
                    self.assertAlmostEqual(res["certified_bound"], cp_upper(res["n_wrong_kept_cal"], res["n_kept_cal"], res["delta"] / (len(res["grid"]) if fn is certify_v5c else 1)), places=9)


class TestBOperating(unittest.TestCase):
    def test_stage2_failure_counts_only_in_band_full_mode(self):
        df = pd.DataFrame({"B": [False] * 4, "fail_stage1": [0, 0, 1, 0], "fail_stage2": [1, 1, 0, 0]})
        s1 = np.array([0.05, 0.5, 0.5, 0.5]); a, b = 0.1, 0.9                   # row 0 in the fast-keep lane, rows 1-3 in the band
        np.testing.assert_array_equal(P.b_operating(df, 0.15, "full", s1, a, b), [False, True, True, False])
        np.testing.assert_array_equal(P.b_operating(df, 0.15, "fast", s1, a, b), [False, False, True, False])


class TestPipelineOnDevelopment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from devdata import load_dev, splits
        cls.d = load_dev()
        cls.tr, cls.ca, cls.te = splits(cls.d, 7)
        cls.bundle = P.fit(cls.tr)

    def test_B_counts(self):
        self.assertEqual(int(self.d[self.d.fmtk == "mc"].B.sum()), 48)
        self.assertEqual(int(self.d[self.d.fmtk == "nonmc"].B.sum()), 6)

    def test_models_exclude_B_but_index_keeps_all(self):
        self.assertEqual(len(self.bundle["knn"]["train_wrong"]), len(self.tr))
        for f in P.FORMATS:
            self.assertEqual(self.bundle["train"][f]["n"], int(((self.tr.fmtk == f) & (~self.tr.B)).sum()))

    def test_novelty_from_training_non_B(self):
        t = self.bundle["train"]["mc"]["knn_sim_top"]
        self.assertAlmostEqual(self.bundle["novelty"]["mc"]["knn_sim_top_p01"], float(np.quantile(t, 0.01)))
        self.assertIn("training", self.bundle["novelty"]["all"]["source"])

    def test_calibration_labels_never_change_grid(self):
        n = {f: int((self.ca.fmtk == f).sum()) for f in P.FORMATS}
        pre = P.precalibrate(self.bundle, n)
        flipped = self.ca.copy(); flipped["wrong"] = 1 - flipped["wrong"]
        pre2 = P.precalibrate(self.bundle, n)
        self.assertEqual(pre, pre2)
        cs = P.score(self.bundle, self.ca); cs2 = P.score(self.bundle, flipped)
        t1 = P.certify(self.bundle, pre, cs); t2 = P.certify(self.bundle, pre, cs2)
        for k in t1:
            self.assertEqual(t1[k]["grid"], t2[k]["grid"]); self.assertEqual(t1[k]["start_index"], t2[k]["start_index"])

    def test_B_rows_excluded_from_counts(self):
        n = {f: int((self.ca.fmtk == f).sum()) for f in P.FORMATS}
        pre = P.precalibrate(self.bundle, n); cs = P.score(self.bundle, self.ca)
        thr = P.certify(self.bundle, pre, cs)
        for (al, mode, f, proc), r in thr.items():
            self.assertEqual(r["n_rows"] - r["n_B"], int((~cs[cs.fmtk == f].B).sum()))
            if r["threshold"] is not None:
                x, so, bo, _ = P.op_score(self.bundle, cs, f, al, mode)
                keep = (~bo) & (so <= r["threshold"])
                self.assertEqual(int(keep.sum()), r["n_kept_cal"])
                self.assertEqual(int(x.wrong.values[keep].sum()), r["n_wrong_kept_cal"])

    def test_decide_never_keeps_B(self):
        n = {f: int((self.ca.fmtk == f).sum()) for f in P.FORMATS}
        pre = P.precalibrate(self.bundle, n); cs = P.score(self.bundle, self.ca); thr = P.certify(self.bundle, pre, cs)
        ts = P.score(self.bundle, self.te)
        for al in P.ALPHAS:
            for mode in P.MODES:
                d = P.decide(self.bundle, thr, ts, al, mode)
                self.assertFalse((d.keep & d.B).any())


class TestDedup(unittest.TestCase):
    def test_normalisation_and_arith_canon(self):
        from dedup import norm_text
        from build_pool import arith_canon
        self.assertEqual(norm_text("Hello,  WORLD!"), "hello world")
        q = "What?\nA) x\nB) y\nC) z\nD) w\nAnswer with only the letter (A, B, C, or D)."
        self.assertEqual(norm_text(q), "what x y z w")
        self.assertEqual(arith_canon("What is 3 + 5?"), arith_canon("What is 5 + 3?"))
        self.assertNotEqual(arith_canon("What is 3 - 5?"), arith_canon("What is 5 - 3?"))

    def test_similar_pairs_order_invariant(self):
        from dedup import similar_pairs
        t = ["the cat sat on the mat", "a cat sat on a mat", "quantum field theory", "the dog ran", "the cat sat on the mat today"]
        r, c, _ = similar_pairs(sorted(t), 0.4)
        pairs = set(tuple(sorted((sorted(t)[i], sorted(t)[j]))) for i, j in zip(r, c))
        self.assertIn(tuple(sorted(("the cat sat on the mat", "the cat sat on the mat today"))), pairs)


class TestRouterCertifiedConfiguration(unittest.TestCase):
    def test_substring_escalated_and_override_ignored(self):
        from care_router.router import CareRouter
        from tests.test_router import FakeLarge, FakeSmall
        import joblib, json
        art = joblib.load(os.path.join(ROOT, "artifacts", "care_model.joblib"))
        th = json.load(open(os.path.join(ROOT, "artifacts", "care_thresholds.json")))
        art = dict(art); art["certified_configuration"] = {"escalate_substring": True, "ignore_answer_type_override": True, "escalate_novel": False}
        r = CareRouter(art, th, small=FakeSmall(text="Paris"), large=FakeLarge(answer="Paris"))
        out = r.route("What is the capital of France?", target=0.15)
        self.assertIn("outside the certified population", out["lane"])
        self.assertEqual(out["small_calls"], 0)
        out2 = r.route("What is the capital of France?", target=0.15, answer_type="numeric")
        self.assertIn("outside the certified population", out2["lane"])

    def test_v4_behaviour_unchanged_without_flag(self):
        from care_router.router import CareRouter
        from tests.test_router import FakeLarge, FakeSmall
        r = CareRouter.load(os.path.join(ROOT, "artifacts"), small=FakeSmall(text="Paris"), large=FakeLarge(answer="Paris"))
        out = r.route("What is the capital of France?", target=0.15)
        self.assertNotIn("outside the certified population", str(out["lane"]))


class TestKeyScan(unittest.TestCase):
    def test_no_groq_key_in_research_outputs(self):
        import re
        pat = re.compile(r"gsk_[A-Za-z0-9]{20,}")
        for base in ("research", "logs", "artifacts_v5f"):
            for dp, _, fs in os.walk(os.path.join(ROOT, base)):
                for f in fs:
                    if f.endswith((".json", ".jsonl", ".csv", ".log", ".md", ".txt")):
                        with open(os.path.join(dp, f), errors="ignore") as fh:
                            self.assertIsNone(pat.search(fh.read()), os.path.join(dp, f))


if __name__ == "__main__":
    unittest.main()
