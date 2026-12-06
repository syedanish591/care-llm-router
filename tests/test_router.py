"""Unit tests for the CARE router core. No Ollama or Groq needed (fake clients).
Run from the project folder:  python3 -m unittest tests.test_router -v
Needs artifacts/ (python3 -m care_router.train) and data/phaseB_unified_fmt.csv + data/care_optscore.csv."""
import json
import os
import unittest

import numpy as np
import pandas as pd

from care_router import CareRouter
from care_router.clients import LargeModelClient, LargeModelUnavailable, SmallModelError
from care_router.router import ArtifactError
from care_router.features import answer_type_of, display_text, parse_free_text, CONF, LET, MC_PAT, STAGE1, build_prompt, embed, format_of, knn_features, orig_index, os_features

from care_collect.paths import ARTIFACT_DIR as ART, DATA_DIR as DATA  # noqa: E402


class FakeSmall(object):
    def __init__(self, text="B", extras=None, probs=None, shifted=None, samples=None, down=False, fail_extra=False):
        self.down, self.fail_extra = down, fail_extra
        self.text, self.extras = text, extras or {c: 0.0 for c in CONF}
        self.probs = probs or {s: [0.05, 0.85, 0.05, 0.05] for s in range(4)}
        self.shifted, self.samples, self.calls = shifted, samples, []

    def health(self):
        return not self.down

    def greedy(self, prompt):
        self.calls.append("greedy")
        if self.down:
            raise SmallModelError("ConnectionError")
        return self.text, 0.1, dict(self.extras)

    def short(self, prompt, seed=None):
        self.calls.append("short")
        if self.down or self.fail_extra:
            raise SmallModelError("short answer failed")
        return "Paris"

    def letter_probs(self, prompt, shift):
        self.calls.append("os%d" % shift)
        if self.down:
            raise SmallModelError("ConnectionError")
        return list(self.probs[shift])

    def shifted_answer(self, prompt, shift):
        self.calls.append("perm%d" % shift)
        if self.fail_extra:
            raise SmallModelError("permutation call failed")
        m = MC_PAT.match(prompt)
        opts = [m.group(i) for i in (2, 3, 4, 5)]
        order = [(i + shift) % 4 for i in range(4)]
        from care_collect import common as cc
        orig = cc.extract_letter(str(self.text))
        want = self.shifted if self.shifted is not None else (opts[LET.index(orig)] if orig else None)
        if want is None:
            return "unsure", order, opts
        return LET[order.index(opts.index(want))], order, opts

    def sample(self, prompt, seed, num_predict=768):
        self.calls.append("sample")
        if self.fail_extra:
            raise SmallModelError("sample failed")
        return self.samples[seed % 3] if self.samples else self.text

    @staticmethod
    def key(text, fmt):
        from care_collect.selfcons import key
        return key(text, fmt)


class FakeLarge(object):
    def __init__(self, answer="C", up=True, alt=None):
        self.ans, self.up, self.alt, self.calls = answer, up, alt, 0

    def available(self):
        return True

    def answer(self, prompt):
        self.calls += 1
        if not self.up:
            raise LargeModelUnavailable("quota")
        return self.ans, 0.2, {}

    def second_opinion_letter(self, prompt):
        return (self.alt or self.ans), "fake-second"


MCQ = build_prompt("Which planet is known as the red planet?", ["Venus", "Mars", "Jupiter", "Saturn"])


class TestRouter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = CareRouter.load(ART)

    def make(self, small, large, always_full=False):
        th = self.base.th
        if always_full:                                   # remove the fast lanes so every query takes the full path
            th = json.loads(json.dumps(th))
            for a in th["thresholds"].values():
                for f in a.values():
                    f["fast_keep_if_s1_le"] = f["fast_escalate_if_s1_ge"] = None
        return CareRouter(self.base.art, th, small=small, large=large)

    # ---------------- hardening tests
    def test_input_validation(self):
        r = self.make(FakeSmall(), FakeLarge())
        with self.assertRaises(ValueError):
            r.route()
        with self.assertRaises(ValueError):
            r.route("   ")
        with self.assertRaises(ValueError):
            r.route("What is 2+2?", target=0.12)
        with self.assertRaises(ValueError):
            r.route("What is 2+2?", answer_type="date")
        with self.assertRaises(ValueError):
            r.route(question="Pick one", options=["a", "b", "c"])

    def test_small_model_down_escalates(self):
        s, l = FakeSmall(down=True), FakeLarge(answer="4")
        res = self.make(s, l).route("What is 2+2?", target=0.15)
        self.assertEqual(res["decision"], "escalate")
        self.assertIn("small model failed", res["lane"])
        self.assertEqual(l.calls, 1)

    def test_both_models_down_is_reported_not_crashed(self):
        res = self.make(FakeSmall(down=True), FakeLarge(up=False)).route(MCQ, target=0.15)
        self.assertEqual(res["decision"], "unavailable")
        self.assertIsNone(res["answer"])
        self.assertTrue(res["uncertain"])

    def test_extra_pass_failure_escalates(self):
        for q in (MCQ, "What is 12 * 7?"):
            s = FakeSmall(text="B" if q == MCQ else "84", fail_extra=True)
            res = self.make(s, FakeLarge(answer="B" if q == MCQ else "84"), always_full=True).route(q, target=0.20)
            self.assertEqual(res["decision"], "escalate", q)
            self.assertIn("small model failed", res["lane"])

    def test_unsupported_mc_template_skips_small(self):
        q = "Which is a mammal?\nA) Shark\nB) Dolphin\nC) Trout"
        s = FakeSmall()
        res = self.make(s, FakeLarge(answer="B")).route(q, target=0.15)
        self.assertEqual(res["format"], "unsupported")
        self.assertEqual(s.calls, [])
        self.assertEqual(res["answered_by"], "large")
        res = self.make(FakeSmall(), FakeLarge(up=False)).route(q, target=0.15)
        self.assertEqual(res["decision"], "unavailable")    # never answer an uncalibrated format from the small model

    def test_windows_line_endings_still_mc(self):
        res = self.make(FakeSmall(), FakeLarge()).route(MCQ.replace("\n", "\r\n"), target=0.15)
        self.assertEqual(res["format"], "mc")

    def test_long_prompt_skips_small(self):
        s = FakeSmall()
        res = self.make(s, FakeLarge(answer="ok")).route("Summarise: " + "word " * 4000, target=0.15)
        self.assertIn("too long", res["lane"])
        self.assertEqual(s.calls, [])

    def test_fast_mode_never_runs_extra_passes(self):
        if "thresholds_fast" not in self.base.th:
            self.skipTest("artifacts without fast thresholds")
        for q in ("What is 12 * 7?", "Who wrote Hamlet?"):
            s = FakeSmall(text="84" if "12" in q else "Shakespeare", samples=["1", "2", "3"])
            res = self.make(s, FakeLarge(answer="x")).route(q, target=0.15, fast=True)
            self.assertNotIn("sample", s.calls)
            self.assertTrue(res["fast_mode"])
            self.assertIn(res["decision"], ("keep_small", "escalate"))
        s = FakeSmall()
        res = self.make(s, FakeLarge(answer="B")).route(MCQ, target=0.15, fast=True)
        self.assertFalse(res["fast_mode"])                      # MC keeps its (cheap) extra passes

    def test_novelty_flag_is_reported(self):
        res = self.make(FakeSmall(text="84"), FakeLarge(answer="84")).route("What is 12 * 7?", target=0.20)
        self.assertIn(res["novel_query"], (True, False))

    def test_artifact_version_mismatch_is_rejected(self):
        art = dict(self.base.art)
        art["sklearn_version"] = "0.0.1"
        with self.assertRaises(ArtifactError):
            CareRouter(art, self.base.th)

    def test_groq_rate_limit_does_not_hang(self):
        import time as _t
        from unittest import mock
        class R(object):
            def __init__(self, code, text="", headers=None, js=None):
                self.status_code, self.text, self.headers, self._js = code, text, headers or {}, js
            def json(self):
                return self._js
        c = LargeModelClient(max_wait_s=2)
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "test"}):
            with mock.patch("requests.Session.post", return_value=R(429, "Rate limit. Please try again in 45s", {"retry-after": "45"})):
                t0 = _t.time()
                with self.assertRaises(LargeModelUnavailable):
                    c.answer("hi")
                self.assertLess(_t.time() - t0, 3)
            with mock.patch("requests.Session.post", return_value=R(429, "Limit tokens per day (TPD) reached")):
                with self.assertRaises(LargeModelUnavailable):
                    c.answer("hi")
            with mock.patch("requests.Session.post", return_value=R(401, "bad key")):
                with self.assertRaises(LargeModelUnavailable):
                    c.answer("hi")
            ok = R(200, js={"choices": [{"message": {"content": "The answer is 4."}}], "usage": {"completion_tokens": 5}})
            with mock.patch("requests.Session.post", return_value=ok):
                self.assertEqual(c.answer("hi")[0], "The answer is 4.")

    def test_prompt_template_and_format(self):
        self.assertEqual(format_of(MCQ), "mc")
        self.assertEqual(format_of("What is 12 * 7?"), "nonmc")
        self.assertTrue(MCQ.endswith("Answer with only the letter (A, B, C, or D)."))

    def test_answer_type_from_question_not_answer(self):
        # regression: a factual question whose answer mentions a year must not be graded as numeric
        self.assertEqual(answer_type_of("What is the capital of Australia?"), "substring")
        self.assertEqual(answer_type_of("How many legs do three spiders have?"), "numeric")
        self.assertEqual(answer_type_of("What is 17 * 23?"), "numeric")
        s = FakeSmall(text="Canberra, which became the capital in 1913.", samples=["Canberra", "Canberra", "Sydney"])
        r = self.make(s, FakeLarge(answer="Canberra")).route("What is the capital of Australia?", target=0.20)
        if r["decision"] == "keep_small":
            self.assertIn("Canberra", r["answer"])

    def test_free_text_detection(self):
        cases = {"What is 17*23?": "numeric", "Who wrote Hamlet?": "text",
                 "Which planet is red?\nA) Venus\nB) Mars\nC) Jupiter\nD) Saturn": "mc",
                 "Which planet is red?\na. Venus\nb. Mars\nc. Jupiter\nd. Saturn": "mc",
                 "Which planet is red? A) Venus B) Mars C) Jupiter D) Saturn": "mc",
                 "Which planet is red?\nOptions:\n1) Venus\n2) Mars\n3) Jupiter\n4) Saturn": "mc",
                 "Which is a mammal?\nA) Shark\nB) Dolphin\nC) Trout": "unsupported_mc",
                 "Plan: A. wake up early and run. Then eat.": "text"}
        for text, kind in cases.items():
            prompt, k, _q, _o = parse_free_text(text)
            self.assertEqual(k, kind, text)
            if k == "mc":
                self.assertEqual(format_of(prompt), "mc")
                self.assertEqual(prompt, MCQ.replace("known as the red planet", "red"))

    def test_display_cuts_invented_followup(self):
        t = "Total is $12.\n\nHer change is $20 - $12 = $8.\n\n\n\nA shop offers 5% off for 5 or more pens. How much change?"
        self.assertNotIn("5%", display_text(t))
        from care_collect import common as cc
        self.assertEqual(cc.parse_answer(display_text(t), "numeric"), "8")

    def test_mc_skipped_at_10_percent(self):
        s, l = FakeSmall(), FakeLarge()
        r = self.make(s, l).route(MCQ, target=0.10)
        self.assertEqual(r["answered_by"], "large")
        self.assertEqual(s.calls, [])                      # small model never called
        self.assertTrue(r["lane"].startswith("skip_small"))

    def test_loop_escalates(self):
        s = FakeSmall(text="")
        s.extras = {"small_loop": 1}
        r = self.make(s, FakeLarge()).route("What is 2+2?", target=0.15)
        self.assertEqual(r["decision"], "escalate")
        self.assertIn("looped", r["lane"])

    def test_unparseable_mc_escalates(self):
        r = self.make(FakeSmall(text="I am not sure."), FakeLarge()).route(MCQ, target=0.15)
        self.assertIn("unparseable", r["lane"])

    def test_fallback_when_large_down(self):
        r = self.make(FakeSmall(text="I am not sure."), FakeLarge(up=False)).route(MCQ, target=0.15)
        self.assertEqual(r["decision"], "fallback_small")
        self.assertTrue(r["uncertain"])
        self.assertEqual(r["answer"], "B")                 # option-score argmax (B=0.85 in every order)

    def test_remembered_large_answer_is_flagged(self):
        big = FakeLarge(answer="B")
        r = self.make(FakeSmall(text="I am not sure."), big).route(MCQ, target=0.15)
        self.assertEqual(r["decision"], "escalate")
        self.assertNotIn("large_cached", r)
        big.answer = lambda p: ("B", 0.0, {"large_prompt_tokens": 0, "large_completion_tokens": 0, "large_cached": True})
        r = self.make(FakeSmall(text="I am not sure."), big).route(MCQ, target=0.15)
        self.assertTrue(r["large_cached"])
        self.assertEqual(r["large_tokens"], 0)

    def test_second_opinion_warning(self):
        r = self.make(FakeSmall(text="I am not sure."), FakeLarge(answer="C", alt="D")).route(MCQ, target=0.15, second_opinion=True)
        self.assertIsNotNone(r["warning"])
        self.assertIn("second large model disagrees", r["warning"])

    def test_decision_consistent_with_threshold(self):
        for target in (0.15, 0.20):
            r = self.make(FakeSmall(), FakeLarge()).route(MCQ, target=target)
            self.assertIn(r["decision"], ("keep_small", "escalate"))
            kept = r["decision"] == "keep_small"
            self.assertEqual(kept, r["composite"] <= r["threshold"])
            if r["lane"].startswith("full"):
                self.assertEqual(r["small_calls"], 8)       # greedy + os0 + 3 perms + 3 option scores

    def test_nonmc_self_consistency_path(self):
        s = FakeSmall(text="The answer is 84.", samples=["84", "84", "85"])
        r = self.make(s, FakeLarge(answer="84")).route("What is 12 * 7?", target=0.20)
        self.assertIn(r["decision"], ("keep_small", "escalate"))
        if r["lane"].startswith("full"):
            self.assertEqual(s.calls.count("sample"), 3)

    def test_platt_calibrator_is_strictly_increasing(self):
        cal = self.base.art.get("calibration")
        self.assertIsNotNone(cal, "artifact has no calibrator -- retrain")
        grid = np.linspace(0.001, 0.999, 500)
        for f in ("mc", "nonmc"):
            for stage in ("stage1", "stage2"):
                self.assertIsNotNone(cal[f][stage])
                self.assertGreater(cal[f][stage]["a"], 0)
                v = [self.base._calibrated(stage, f, float(r)) for r in grid]
                self.assertTrue(all(b > a for a, b in zip(v, v[1:])))
                self.assertTrue(all(0 < x < 1 for x in v))

    def test_calibrated_risk_is_display_only(self):
        """Same queries with and without the calibrator: every decision, lane, risk and answer is identical."""
        d = pd.read_csv(os.path.join(DATA, "phaseB_unified_fmt.csv"))
        o = pd.read_csv(os.path.join(DATA, "care_optscore.csv")).drop_duplicates("query")
        d = d[d.ood == 0].drop_duplicates("query")
        rng = np.random.RandomState(1)
        rows = pd.concat([d[d.format == "mc_letter"].sample(20, random_state=rng), d[d.format == "numeric"].sample(20, random_state=rng)])
        nocal = dict(self.base.art)
        nocal.pop("calibration", None)
        n_cal = 0
        for _, r in rows.iterrows():
            fmtk = "mc" if r.format == "mc_letter" else "nonmc"
            ex = {c: r[c] for c in CONF if c != "ans_len"}
            probs = None
            if fmtk == "mc":
                orow = o[o["query"] == r["query"]].iloc[0]
                probs = {s: [orow["s%d_p%s" % (s, L)] for L in LET] for s in range(4)}
            for target in (0.10, 0.15, 0.20):
                for fast in (False, True):
                    out = []
                    for art in (self.base.art, nocal):
                        s = FakeSmall(text=str(r.small_answer_g), extras=ex, probs=probs)
                        out.append(CareRouter(art, self.base.th, small=s, large=FakeLarge(answer="7")).route(
                            r["query"], target=target, fast=fast, answer_type=("numeric" if fmtk == "nonmc" else None)))
                    a, b = out
                    for k in ("decision", "lane", "answered_by", "answer", "composite", "threshold", "risk_stage1", "risk_stage2", "small_calls"):
                        self.assertEqual(a.get(k), b.get(k), k)
                    self.assertIsNone(b["risk_calibrated"])
                    if a["risk_stage1"] is not None:
                        n_cal += 1
                        self.assertTrue(0 < a["risk_calibrated"] < 1)
        self.assertGreater(n_cal, 0)

    def test_stage1_parity_with_training_features(self):
        """Serving-time stage-1 risk == risk computed directly from the training feature table."""
        d = pd.read_csv(os.path.join(DATA, "phaseB_unified_fmt.csv"))
        o = pd.read_csv(os.path.join(DATA, "care_optscore.csv")).drop_duplicates("query")
        d = d[d.ood == 0].drop_duplicates("query")
        d["ans_len"] = d.small_answer_g.astype(str).str.len()
        rng = np.random.RandomState(0)
        rows = pd.concat([d[d.format == "mc_letter"].sample(25, random_state=rng), d[d.format == "numeric"].sample(25, random_state=rng)])
        art = self.base.art
        for _, r in rows.iterrows():
            fmtk = "mc" if r.format == "mc_letter" else "nonmc"
            ex = {c: r[c] for c in CONF if c != "ans_len"}
            probs = None
            feats = {c: r[c] for c in CONF}
            Ek = embed(art["knn"], [r["query"]])
            feats.update(dict(zip(["knn_wrong", "knn_wrong_w", "knn_sim_mean", "knn_sim_top"],
                                  knn_features(Ek, art["knn"]["train_emb"], np.asarray(art["knn"]["train_wrong"]), k=15)[0])))
            if fmtk == "mc":
                orow = o[o["query"] == r["query"]].iloc[0]
                probs = {s: [orow["s%d_p%s" % (s, L)] for L in LET] for s in range(4)}
                feats.update(os_features([probs[0]], orig_index(r.small_answer_g)))
            X = pd.DataFrame([{c: feats.get(c, np.nan) for c in STAGE1[fmtk]}])[STAGE1[fmtk]].astype(float)
            expect = float(art["models"][fmtk]["stage1"].predict_proba(X)[:, 1][0])
            s = FakeSmall(text=str(r.small_answer_g), extras=ex, probs=probs)
            got = self.make(s, FakeLarge()).route(r["query"], target=0.15, answer_type=("numeric" if fmtk == "nonmc" else None))
            if got["risk_stage1"] is not None:
                self.assertAlmostEqual(got["risk_stage1"], round(expect, 4), places=4)


if __name__ == "__main__":
    unittest.main()
