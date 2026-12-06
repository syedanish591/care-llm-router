"""Tests for certified text answers (amendment A7). No Ollama, Groq or TriviaQA data needed."""
import os
import sys
import unittest

import numpy as np
import pandas as pd

from care_collect.paths import ROOT
from care_router import text_pipeline as T
from care_router.certify import cp_upper
from care_router.features import CONF, SC, SHORT2, TA1, TENT, TQ1, text_entity_features, text_question_answer_features, STAGE2_TEXT, TXT1, TXT2, short_agree_features, text_agree_features, text_normalize, text_stage1_features

sys.path.insert(0, os.path.join(ROOT, "research", "9_text"))

WORDS = ("river capital king queen war island painter novel film actor city mountain ocean planet composer opera "
         "battle empire poet bridge desert lake team sport bird flower").split()


def synthetic(n, seed):
    r = np.random.RandomState(seed)
    q = ["Which %s %s the %s of %s?" % tuple(r.choice(WORDS, 4)) for _ in range(n)]
    risk = r.rand(n)
    d = pd.DataFrame({"query": q, "wrong": (r.rand(n) < 0.15 + 0.7 * risk).astype(int), "B": r.rand(n) < 0.03,
                      "fail_stage1": 0, "fail_stage2": 0, "small_loop": 0})
    for c in CONF + SC + TXT1 + TXT2 + SHORT2 + TQ1 + TA1 + TENT:
        d[c] = risk + 0.3 * r.randn(n)
    return d


class TestTextFeatures(unittest.TestCase):
    def test_normalisation_and_grader(self):
        from tcommon import grade
        self.assertEqual(text_normalize("The Eiffel Tower!"), "eiffel tower")
        self.assertEqual(text_normalize("the."), "")
        self.assertTrue(grade("The capital of Canada is Ottawa.", ["ottawa"]))
        self.assertFalse(grade("It is Toronto.", ["ottawa"]))
        self.assertFalse(grade("Ottawas are birds", ["ottawa"]))          # whole words only
        self.assertTrue(grade("He was Charles Dickens, the novelist", ["charles dickens", "dickens"]))

    def test_feature_values(self):
        f1 = text_stage1_features("What is the capital of Canada?", "The capital of Canada is Ottawa. It is in Ontario.")
        self.assertEqual(f1["txt_new_tokens"], 1.0)
        same = text_agree_features("Ottawa.", ["Ottawa.", "Ottawa.", "Ottawa."])
        self.assertEqual(same["txt_jacc_mean"], 1.0)
        diff = text_agree_features("Ottawa.", ["Toronto.", "Montreal.", "Vancouver."])
        self.assertEqual(diff["txt_jacc_mean"], 0.0)


class TestTextPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = T.fit(synthetic(1200, 0), T.default_cfg("txt"))
        cls.pre = T.precalibrate(cls.b, 1000)

    def test_grid_and_start_ignore_calibration(self):
        c1, c2 = synthetic(1000, 1), synthetic(1000, 1)
        c2["wrong"] = 1 - c2["wrong"]                                    # flip every calibration label
        r1 = T.certify(self.b, self.pre, T.score(self.b, c1)); r2 = T.certify(self.b, self.pre, T.score(self.b, c2))
        for al in T.ALPHAS:
            self.assertEqual(r1[(al, "v5b")]["grid"], r2[(al, "v5b")]["grid"])
            self.assertEqual(r1[(al, "v5b")]["start_index"], r2[(al, "v5b")]["start_index"])

    def test_bounds_valid_and_delta_text(self):
        res = T.certify(self.b, self.pre, T.score(self.b, synthetic(1000, 2)))
        for (al, proc), r in res.items():
            if r["threshold"] is not None and proc == "v5b":
                self.assertLessEqual(r["certified_bound"], al)
                self.assertAlmostEqual(r["certified_bound"], cp_upper(r["n_wrong_kept_cal"], r["n_kept_cal"], 1.0 / 30), places=9)

    def test_b_rows_never_kept(self):
        c = synthetic(1000, 3); c["B"] = True
        s = T.score(self.b, c); thr = T.certify(self.b, self.pre, s)
        for al in T.ALPHAS:
            self.assertFalse(T.decide(self.b, thr, s, al).keep.any())


class TestRouterText(unittest.TestCase):
    """The router uses the text component only with a certified (v5) artifact; otherwise behaviour is unchanged."""

    @classmethod
    def setUpClass(cls):
        import joblib, json
        cls.art = joblib.load(os.path.join(ROOT, "artifacts", "care_model.joblib"))
        cls.th = json.load(open(os.path.join(ROOT, "artifacts", "care_thresholds.json")))
        cfg = T.default_cfg("txt"); cfg["stage1"] = list(cfg["stage1"]); cfg["stage2"] = list(STAGE2_TEXT["txt"])
        cls.bundle = T.fit(synthetic(1200, 0), cfg)

    def text_component(self, threshold):
        th = {"version": "test", "thresholds": {k: {"text": {"skip_small_model": threshold is None, "threshold": threshold,
                                                             "fast_keep_if_s1_le": None, "fast_escalate_if_s1_ge": None}}
                                                for k in ("0.1", "0.15", "0.2")}}
        return {"bundle": self.bundle, "th": th}

    def router(self, text, small_text="The capital of France is Paris."):
        from care_router.router import CareRouter
        from tests.test_router import FakeLarge, FakeSmall
        art = dict(self.art); art["certified_configuration"] = {"escalate_substring": True, "ignore_answer_type_override": True,
                                                                "escalate_novel": False}
        return CareRouter(art, self.th, small=FakeSmall(text=small_text), large=FakeLarge(answer="Paris"), text=text)

    def test_without_text_certificate_text_escalates(self):
        out = self.router(None).route("What is the capital of France?", target=0.15)
        self.assertIn("outside the certified population", out["lane"])

    def test_text_keep_with_permissive_threshold(self):
        out = self.router(self.text_component(10.0)).route("What is the capital of France?", target=0.15)
        self.assertEqual(out["format"], "text")
        self.assertEqual(out["decision"], "keep_small")
        self.assertEqual(out["small_calls"], 4)                          # greedy + 3 samples (no lanes)
        self.assertIsNotNone(out["risk_stage2"])

    def test_text_escalates_with_strict_threshold(self):
        out = self.router(self.text_component(-10.0)).route("What is the capital of France?", target=0.15)
        self.assertEqual(out["decision"], "escalate")

    def test_text_not_certified_at_target_skips_small(self):
        out = self.router(self.text_component(None)).route("What is the capital of France?", target=0.15)
        self.assertEqual(out["small_calls"], 0)

    def test_text_b3_escalates(self):
        out = self.router(self.text_component(10.0), small_text="The.").route("What is the capital of France?", target=0.15)
        self.assertIn("unparseable", out["lane"])

    def test_numeric_unchanged_by_text_component(self):
        a = self.router(None).route("What is 17 + 25?", target=0.15)
        b = self.router(self.text_component(10.0)).route("What is 17 + 25?", target=0.15)
        self.assertEqual(a["format"], b["format"]); self.assertEqual(a["decision"], b["decision"])
        self.assertEqual(a["composite"], b["composite"])

    def test_v4_ignores_text_component(self):
        from care_router.router import CareRouter
        from tests.test_router import FakeLarge, FakeSmall
        r = CareRouter(self.art, self.th, small=FakeSmall(text="Paris"), large=FakeLarge(answer="Paris"), text=self.text_component(10.0))
        self.assertIsNone(r.text)


if __name__ == "__main__":
    unittest.main()


class TestTextSampleCap(unittest.TestCase):
    def test_text_samples_capped_numeric_not(self):
        from care_router import config
        from tests.test_router import FakeSmall
        seen = []

        class Rec(FakeSmall):
            def sample(self, prompt, seed, num_predict=768):
                seen.append(num_predict)
                return FakeSmall.sample(self, prompt, seed, num_predict)
        t = TestRouterText(); TestRouterText.setUpClass()
        from care_router.router import CareRouter
        from tests.test_router import FakeLarge
        art = dict(t.art); art["certified_configuration"] = {"escalate_substring": True, "ignore_answer_type_override": True, "escalate_novel": False}
        r = CareRouter(art, t.th, small=Rec(text="The capital of France is Paris."), large=FakeLarge(answer="Paris"), text=t.text_component(10.0))
        r.route("What is the capital of France?", target=0.15)
        self.assertEqual(seen, [config.TEXT_SAMPLE_TOKENS] * 3)
        self.assertEqual(config.TEXT_SAMPLE_TOKENS, 64)


class TestShortAnswers(unittest.TestCase):
    """Amendment A9: short-answer agreement features and their use in the router."""

    def test_features(self):
        f = short_agree_features("Ottawa", ["Ottawa.", "ottawa", "Toronto", "Ottawa", "Ottawa"], "The capital is Ottawa, in Ontario.")
        self.assertEqual(f["sh_match"], 0.8); self.assertEqual(f["sh_nuniq"], 2.0); self.assertEqual(f["sh_in_verbose"], 1.0)
        self.assertAlmostEqual(f["sh_top"], 5 / 6.0)
        z = short_agree_features("", ["a"], "x")
        self.assertEqual(z["sh_match"], 0.0)
        miss = short_agree_features("Rouen", ["Rouen"] * 5, "The tallest tower is in Paris.")
        self.assertEqual(miss["sh_in_verbose"], 0.0)

    def test_router_makes_short_calls_only_for_short_variant(self):
        from care_router import config
        from care_router.router import CareRouter
        from tests.test_router import FakeLarge, FakeSmall
        t = TestRouterText(); TestRouterText.setUpClass()
        cfg = T.default_cfg("short"); cfg["stage2"] = list(STAGE2_TEXT["short"])
        comp = t.text_component(10.0); comp["bundle"] = T.fit(synthetic(1200, 0), cfg)
        art = dict(t.art); art["certified_configuration"] = {"escalate_substring": True, "ignore_answer_type_override": True, "escalate_novel": False}
        small = FakeSmall(text="The capital of France is Paris.")
        out = CareRouter(art, t.th, small=small, large=FakeLarge(answer="Paris"), text=comp).route("What is the capital of France?", target=0.15)
        self.assertEqual(out["format"], "text")
        self.assertEqual(small.calls.count("short"), 1 + len(config.SHORT_SEEDS))
        base = FakeSmall(text="The capital of France is Paris.")
        CareRouter(art, t.th, small=base, large=FakeLarge(answer="Paris"), text=t.text_component(10.0)).route("What is the capital of France?", target=0.15)
        self.assertEqual(base.calls.count("short"), 0)


class TestA10(unittest.TestCase):
    """Amendment A10: text-only targets 20/25/30%, extra signals, no looser-threshold substitution."""

    def test_alphas(self):
        self.assertEqual(T.ALPHAS, (0.20, 0.25, 0.30))

    def test_features(self):
        f = text_question_answer_features("Who wrote Hamlet in 1600?", "I'm not sure, but it could be Shakespeare in 1601.")
        self.assertEqual(f["q_digit"], 1.0); self.assertEqual(f["a_hedge"], 2.0); self.assertEqual(f["q_wh0"], 1.0)
        e = text_entity_features("Who wrote Hamlet?", "The author was William Shakespeare.", ["William Shakespeare did.", "Marlowe."], "William Shakespeare", ["William Shakespeare"] * 5)
        self.assertEqual(e["ent_n"], 1.0); self.assertEqual(e["ent_cover_samples"], 0.5); self.assertEqual(e["ent_in_short"], 1.0)
        self.assertEqual(text_entity_features("q", "no entities here", [], "", [])["ent_n"], 0.0)

    def test_router_target_rules(self):
        t = TestRouterText(); TestRouterText.setUpClass()
        comp = t.text_component(10.0)
        comp["th"]["thresholds"] = {k: v for k, v in comp["th"]["thresholds"].items() if k != "0.1"}
        comp["th"]["thresholds"]["0.25"] = dict(comp["th"]["thresholds"]["0.2"])
        r = t.router(comp)
        self.assertEqual(r.route("What is the capital of France?", target=0.25)["decision"], "keep_small")      # text-only target
        out = r.route("What is the capital of France?", target=0.10)            # stricter than any text certificate:
        self.assertEqual(out["decision"], "keep_small")                         # the strictest text certificate is used ...
        self.assertEqual(out["certified_target"], min(float(k) for k in comp["th"]["thresholds"]))   # ... and reported
        from care_router import config
        old, config.TEXT_BELOW_MIN = config.TEXT_BELOW_MIN, "escalate"
        try:
            out = r.route("What is the capital of France?", target=0.10)        # previous behaviour, still available
            self.assertEqual(out["small_calls"], 0); self.assertIn("not certifiable", out["lane"])
        finally:
            config.TEXT_BELOW_MIN = old
        with self.assertRaises(ValueError):
            r.route("What is 17 + 25?", target=0.25)                                                              # other formats: not calibrated

