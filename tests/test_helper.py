"""Question helper and remembered large-model answers (no Ollama/Groq calls).  python3 -m unittest tests.test_helper -v"""
import os
import unittest
from unittest import mock

from care_service import helper
from care_service.helper import QuestionHelper, clean_rewrite, needs_rewrite, suggestion_reason, unknown_words, worth_showing

HAVE_DICT = any(os.path.exists(p) for p in helper._DICT_PATHS)


class TestNeedsRewrite(unittest.TestCase):
    def test_bare_phrases_are_restated(self):
        for m in ("amity university hyd", "capital of australia", "Amity University Hyderabad", "boiling point water"):
            self.assertTrue(needs_rewrite(m), m)

    def test_clear_questions_are_left_alone(self):
        for m in ("What is the capital of Australia?", "Who wrote Hamlet?", "In which city is Amity University Hyderabad located?",
                  "Explain how gradient descent works", "Which planet is known as the red planet?"):
            self.assertFalse(needs_rewrite(m), m)

    def test_long_or_multiline_messages_are_left_alone(self):
        self.assertFalse(needs_rewrite("capital " * 13))
        self.assertFalse(needs_rewrite("Which planet?\nA) Venus\nB) Mars\nC) Jupiter\nD) Saturn"))
        self.assertFalse(needs_rewrite("   "))

    @unittest.skipUnless(HAVE_DICT, "no system word list")
    def test_misspelt_words_are_flagged(self):
        self.assertEqual(unknown_words("who developed navidia"), ["navidia"])
        self.assertTrue(needs_rewrite("who developed navidia"))
        self.assertTrue(needs_rewrite("Who inventd the telefone?"))
        self.assertEqual(unknown_words("What is the capital of Australio"), ["Australio"])   # capitalised typos too
        self.assertEqual(unknown_words("Who leads NASA and the USA?"), [])                     # acronyms are skipped
        self.assertTrue(worth_showing("What is the capital of Australio", "What is the capital of Australia?", "typo"))
        # a real name missing from the word list is flagged, but nothing is offered when the model keeps it
        self.assertEqual(unknown_words("Who founded Nvidia?"), ["Nvidia"])
        self.assertFalse(worth_showing("Who founded Nvidia?", "Who founded NVIDIA?", "typo"))


class TestWhenToShow(unittest.TestCase):
    def test_reason(self):
        self.assertEqual(suggestion_reason("capital of australia"), "bare")
        self.assertIsNone(suggestion_reason("What is the capital of Australia?"))

    def test_bare_phrase_shows_a_real_change_only(self):
        self.assertTrue(worth_showing("speed of light", "What is the speed of light?", "bare"))
        self.assertFalse(worth_showing("speed of light", "Speed of light?", "bare"))
        self.assertFalse(worth_showing("speed of light", None, "bare"))

    @unittest.skipUnless(HAVE_DICT, "no system word list")
    def test_full_question_shows_only_a_spelling_fix(self):
        self.assertEqual(suggestion_reason("Who inventd the telefone?"), "typo")
        self.assertTrue(worth_showing("Who inventd the telefone?", "Who invented the telephone?", "typo"))
        # the word list flags lower-case "einstein"; the model keeps it, so a reworded question is not offered
        self.assertFalse(worth_showing("Who taught einstein physics?", "Who taught Einstein about physics?", "typo"))

    def test_suggest_never_raises_and_skips_clear_questions(self):
        with mock.patch.object(QuestionHelper, "_call", side_effect=RuntimeError("down")):
            self.assertIsNone(QuestionHelper().suggest("speed of light"))
        with mock.patch.object(QuestionHelper, "_call", return_value="What is the speed of light?") as m:
            self.assertEqual(QuestionHelper().suggest("speed of light"), "What is the speed of light?")
            self.assertIsNone(QuestionHelper().suggest("Who wrote Hamlet?"))
            self.assertEqual(m.call_count, 1)


class TestCleanRewrite(unittest.TestCase):
    def test_accepts_a_restatement(self):
        self.assertEqual(clean_rewrite("who developed navidia", " Who developed Nvidia?\nIt was founded by"), "Who developed Nvidia?")
        self.assertEqual(clean_rewrite("amity university hyd", 'Question: "Where is Amity University Hyderabad located"'),
                         "Where is Amity University Hyderabad located?")

    def test_rejects_answers_and_changed_meaning(self):
        self.assertIsNone(clean_rewrite("capital of australia", "Canberra."))                 # an answer, words dropped
        self.assertIsNone(clean_rewrite("who developed navidia", "Who developed Tesla?"))      # a name changed
        self.assertIsNone(clean_rewrite("capital of australia", ""))
        self.assertIsNone(clean_rewrite("capital of australia", "Answer: Canberra"))
        self.assertIsNone(clean_rewrite("capital of australia", "x " * 120))


class TestQuestionHelper(unittest.TestCase):
    def test_remembers_until_restart_and_never_raises(self):
        h = QuestionHelper()
        with mock.patch.object(QuestionHelper, "_call", return_value="What is the capital of Australia?") as m:
            self.assertEqual(h.rewrite("capital of australia"), "What is the capital of Australia?")
            self.assertEqual(h.rewrite("Capital of  Australia"), "What is the capital of Australia?")
            self.assertEqual(m.call_count, 1)                                     # second time from memory
        self.assertEqual(len(QuestionHelper()._memo), 0)             # a new helper (restart) starts empty
        with mock.patch.object(QuestionHelper, "_call", side_effect=RuntimeError("ollama down")):
            self.assertIsNone(QuestionHelper().rewrite("capital of france"))

    def test_identical_restatement_is_not_shown(self):
        with mock.patch.object(QuestionHelper, "_call", return_value="Who developed Nvidia?"):
            self.assertIsNone(QuestionHelper().rewrite("who developed nvidia"))


class R(object):
    status_code, headers, text = 200, {}, ""

    def __init__(self, content):
        self._j = {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 50, "completion_tokens": 20}}

    def json(self):
        return self._j


class TestRememberedLargeAnswers(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {"GROQ_API_KEY": "test-key"})
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def test_same_prompt_calls_groq_once_and_uses_no_tokens(self):
        from care_router.clients import LargeModelClient
        c = LargeModelClient()
        with mock.patch("requests.Session.post", return_value=R("Canberra")) as post:
            t1, _, ex1 = c.answer("What is the capital of Australia?")
            t2, _, ex2 = c.answer("What is the capital of Australia?")
            c.answer("What is the capital of France?")
        self.assertEqual((t1, t2), ("Canberra", "Canberra"))
        self.assertEqual(post.call_count, 2)
        self.assertFalse(ex1["large_cached"])
        self.assertTrue(ex2["large_cached"])
        self.assertEqual(ex2["large_prompt_tokens"] + ex2["large_completion_tokens"], 0)   # nothing charged to the budget

    def test_memory_resets_with_a_new_client_and_can_be_off(self):
        from care_router.clients import LargeModelClient
        with mock.patch("requests.Session.post", return_value=R("Canberra")) as post:
            LargeModelClient().answer("q")
            LargeModelClient().answer("q")                                   # a restart builds a new client
            self.assertEqual(post.call_count, 2)
            c = LargeModelClient()
            c.answer("q")
            c.forget()
            c.answer("q")
            self.assertEqual(post.call_count, 4)
        with mock.patch.dict(os.environ, {"CARE_REMEMBER_LARGE": "0"}), \
                mock.patch("requests.Session.post", return_value=R("Canberra")) as post:
            c = LargeModelClient()
            c.answer("q")
            c.answer("q")
            self.assertEqual(post.call_count, 2)

    def test_failures_are_not_remembered(self):
        from care_router.clients import LargeModelClient, LargeModelUnavailable
        c = LargeModelClient()
        with mock.patch("requests.Session.post", return_value=R("   ")):
            with self.assertRaises(LargeModelUnavailable):
                c.answer("q")
        with mock.patch("requests.Session.post", return_value=R("Canberra")) as post:
            self.assertEqual(c.answer("q")[0], "Canberra")
            self.assertEqual(post.call_count, 1)


if __name__ == "__main__":
    unittest.main()
