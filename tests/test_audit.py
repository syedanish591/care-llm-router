"""Regression tests for the 2026-12 audit fixes (no Ollama or Groq needed).
    python3 -m unittest tests.test_audit -v"""
import json
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CARE_NO_AUTOAPP", "1")

from care_router.features import answer_type_of, looks_long_form, looks_quantitative, parse_free_text  # noqa: E402


class TestPopulationFilter(unittest.TestCase):
    """A digit does not make a calculation; explanations are not short facts (research/11_audit/population_rules.py)."""

    def test_factual_questions_with_numbers_are_not_calculations(self):
        for q in ("Which 1960s band sang Yellow Submarine?", "Who won the 2010 FIFA World Cup?",
                  "Who had a 70s No 1 hit with Billy, Don't Be A Hero?"):
            self.assertEqual(answer_type_of(q), "numeric")          # the frozen rule, unchanged
            self.assertFalse(looks_quantitative(q), q)
            self.assertEqual(parse_free_text(q)[1], "text", q)

    def test_calculations_and_word_problems_stay_numeric(self):
        for q in ("What is 17 * 23?", "What is 1,234 + 5,678?", "Riya buys 4 pens at $3 each. How much does she pay?",
                  "Sally Two is three years older than Granny Red. If Sally Four is 8 years old, what's the total age?",
                  "When Marcus wakes up, his house is 40 degrees. He bakes for 3 hours. What is the final temperature?"):
            self.assertTrue(looks_quantitative(q), q)
            self.assertEqual(parse_free_text(q)[1], "numeric", q)

    def test_long_form_requests(self):
        for q in ("Explain gradient descent", "explain gradient descent", "Why is the sky blue?",
                  "Compare TCP and UDP.", "Give me three tips for sleeping better", "How do I install Python?"):
            self.assertTrue(looks_long_form(q), q)
        for q in ("What is the capital of Australia?", "Derived from naval artillery, what is the top edge of a boat called?",
                  "Composers Haydn and Schubert were born in which country?", "Give an example of an 'ordinal number'?",
                  "Who wrote Hamlet?"):
            self.assertFalse(looks_long_form(q), q)


class TestRouterFilter(unittest.TestCase):
    def _routers(self):
        import joblib
        from care_router.router import CareRouter
        from tests.test_router import FakeLarge, FakeSmall
        art = joblib.load(os.path.join(ROOT, "artifacts", "care_model.joblib"))
        th = json.load(open(os.path.join(ROOT, "artifacts", "care_thresholds.json")))
        cert = dict(art); cert["certified_configuration"] = {"escalate_substring": True, "ignore_answer_type_override": True,
                                                              "escalate_novel": False}
        text = CareRouter.load_text(os.path.join(ROOT, "artifacts_v5t"))      # the real certified text component
        s1, s2 = FakeSmall(text="The Beatles"), FakeSmall(text="The Beatles were the 1960s band.")
        return (CareRouter(cert, th, small=s1, large=FakeLarge(answer="The Beatles"), text=text), s1,
                CareRouter(art, th, small=s2, large=FakeLarge(answer="The Beatles")), s2)

    def test_certified_router_escalates_out_of_population_when_configured(self):
        from care_router import config
        r, small, _, _ = self._routers()
        old, config.OUTSIDE_POPULATION = config.OUTSIDE_POPULATION, "escalate"
        try:
            out = r.route("Which 1960s band sang Yellow Submarine?", target=0.15)
            self.assertIn("outside the certified populations", out["lane"])
            out = r.route("Explain gradient descent", target=0.20)
            self.assertIn("long-form", out["lane"])
            self.assertFalse(out["covered"])
            self.assertEqual(small.calls, [])
            self.assertEqual(out["answered_by"], "large")
        finally:
            config.OUTSIDE_POPULATION = old

    def test_uncovered_questions_get_the_text_risk_check_and_are_labelled(self):
        from care_router import config
        r, small, _, _ = self._routers()
        self.assertEqual(config.OUTSIDE_POPULATION, "risk_check")
        rule = r._rule_uncovered(0.15)
        self.assertEqual(rule["uncovered_rule_from_target"], 0.20)            # strictest text threshold, never looser
        out = r.route("Which 1960s band sang Yellow Submarine?", target=0.15)
        self.assertFalse(out["covered"])
        self.assertEqual(out["outside_population"], "factual question containing a number")
        self.assertEqual(out["format"], "text")
        self.assertTrue(small.calls)                                            # answered (or checked) locally first
        out = r.route("What is 17 * 23?", target=0.15)
        self.assertTrue(out["covered"])

    def test_uncertified_router_answers_factual_number_questions_as_text(self):
        _, _, v4, small = self._routers()
        out = v4.route("Which 1960s band sang Yellow Submarine?", target=0.15, use_large=False)
        self.assertNotEqual(out.get("answer"), "1960")            # not parsed as a calculation
        self.assertIn("Beatles", str(out.get("answer")))
        self.assertTrue(small.calls)                               # v4 still answers locally (its own, uncertified rules)


class TestUnavailableMessage(unittest.TestCase):
    def test_large_only_question_without_key_does_not_blame_ollama(self):
        from care_service.chat import chat_view
        v = chat_view({"decision": "unavailable", "answered_by": None, "large_error": "GROQ_API_KEY not set",
                       "lane": "skip_small (multiple choice not in the calibrated 4-option template)"}, "unsupported_mc",
                      ["Shark", "Dolphin", "Trout"], question="Which is a mammal?")
        self.assertIn("needs the large model", v["reply"])
        self.assertIn("Groq key", v["reply"])
        self.assertNotIn("Ollama", v["reply"])


class TestUncoveredNote(unittest.TestCase):
    def test_local_answer_outside_population_is_labelled(self):
        from care_service.chat import chat_view
        v = chat_view({"decision": "keep_small", "answered_by": "small", "answer": "The Beatles.", "answer_text": "The Beatles.",
                       "covered": False, "outside_population": "factual question containing a number"}, "text", None,
                      question="Which 1960s band sang Yellow Submarine?")
        self.assertTrue(any("not covered by the error guarantee" in n for n in v["notes"]))


class TestTextBelowMinimum(unittest.TestCase):
    def test_no_per_answer_note(self):
        # owner request (6 Dec): no yellow note per answer; the hint under the box says "short facts: 20%"
        from care_service.chat import chat_view, CHAT_PAGE
        v = chat_view({"decision": "keep_small", "answered_by": "small", "answer": "Canberra.", "answer_text": "Canberra.",
                       "target": 0.15, "certified_target": 0.2, "covered": True}, "text", None, question="Capital of Australia?")
        self.assertEqual(v["notes"], [])
        self.assertIn("short facts: 20%", CHAT_PAGE)


class TestNumericDisplay(unittest.TestCase):
    def test_conflicting_final_numbers_show_no_headline(self):
        from care_service.chat import chat_view
        v = chat_view({"decision": "keep_small", "answer": "336", "answered_by": "small",
                       "answer_text": "The result is -11. Since 347 is larger than 336, the difference will be negative."},
                      "numeric", None, question="What is 336 - 347?")
        self.assertEqual(v["reply"], "")
        self.assertEqual(v["layout"], "long")
        self.assertTrue(any("more than one possible final result" in n for n in v["notes"]))

    def test_clear_numbers_keep_their_headline(self):
        from care_service.chat import chat_view
        v = chat_view({"decision": "keep_small", "answer": "8", "answered_by": "small",
                       "answer_text": "4 x $3 = $12, so the change is $20 - $12 = $8."}, "numeric", None, question="q")
        self.assertEqual(v["reply"], "8")
        self.assertEqual(v["layout"], "short")


if __name__ == "__main__":
    unittest.main()


class TestLeadSentence(unittest.TestCase):
    def test_initials_do_not_end_the_sentence(self):
        from care_service.chat import _lead
        self.assertEqual(_lead("J.K. Rowling wrote the Harry Potter series. It has seven books."),
                         "J.K. Rowling wrote the Harry Potter series.")
        self.assertEqual(_lead("J. K. Rowling wrote it. Seven books."), "J. K. Rowling wrote it.")
        self.assertEqual(_lead("The capital is Canberra. It was chosen in 1908."), "The capital is Canberra.")


class TestContactDetailsWarning(unittest.TestCase):
    AMITY = ("| Detail | Information |\n|---|---|\n| Full Address | Plot No. 24, Amity Knowledge Park, Shamirpet, "
             "Hyderabad - 500078 |\n| Pin Code | 500078 |\n| Phone | +91 40 4003 8800 |\n| Website | https://www.amity.edu/hyderabad/ |")

    def test_detects_contact_details(self):
        from care_service.chat import has_contact_details as h
        self.assertTrue(h(self.AMITY))
        for t in ("See https://example.org for more.", "Visit www.example.org", "Mail info@example.org",
                  "Call +1 (415) 555-0100.", "Phone: 040 2345 6789", "The pincode is 500108.", "Address: 10 Downing St.", "The campus address is Aerocity."):
            self.assertTrue(h(t), t)
        for t in ("The speed of light is 299,792,458 m/s.", "Canberra is the capital of Australia.",
                  "The population was 1,428,627,663 in 2023.", "Mount Everest is 8,849 m tall.",
                  "Attention layers address this problem by weighting tokens.", ""):
            self.assertFalse(h(t), t)

    def test_note_only_on_large_model_answers(self):
        from care_service.chat import chat_view, CONTACT_NOTE
        big = {"decision": "escalate", "answered_by": "large", "answer": self.AMITY, "answer_text": self.AMITY, "target": 0.15}
        self.assertIn(CONTACT_NOTE, chat_view(big, "text", None, question="Where is Amity University Hyderabad?")["notes"])
        plain = dict(big, answer="Canberra.", answer_text="The capital of Australia is Canberra.")
        self.assertNotIn(CONTACT_NOTE, chat_view(plain, "text", None, question="Capital of Australia?")["notes"])
        small = dict(big, decision="keep_small", answered_by="small")
        self.assertNotIn(CONTACT_NOTE, chat_view(small, "text", None, question="Where is it?")["notes"])
