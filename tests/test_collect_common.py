"""Answer-parser checks (no network needed).  python3 -m unittest tests.test_collect_common"""
from care_collect.common import extract_letter, extract_number, old_extract_letter, score_answer

LETTER_CASES = [
    ("B", "B"),
    ("B) Paris", "B"),
    ("(C)", "C"),
    ("The answer is C.", "C"),
    ("Answer: D", "D"),
    ("**C**", "C"),
    # the old grader's failure mode: article "a" / leading "A" before the real answer
    ("Let me think. a triangle has three sides, so the answer is B", "B"),
    ("A triangle has three sides. The answer is B", "B"),
    ("I think a good choice is not obvious here", None),
    ("A bird flies south in winter because of many things", None),  # unparseable -> None, not 'A'
    ("", None),
    ("The correct answer is **A)** Mitochondria", "A"),
    ("D - Spain\n\nBasque is an Indo-European language isolate", "D"),
    ("C Excluded, because his opinion is based upon facts", "C"),
    ("A person with a rating of 4 on the Kinsey scale would be classified as:\n\nB) heterosexual with substantial experience.", "B"),
    ("A - Managing the Learning Organisation.", "A"),
]

NUMBER_CASES = [
    ("The answer is 18.", "18"),
    ("She has 5 apples, then 13 more, so 18.", "18"),
    ("Total = $1,200", "1200"),
    ("The answer is 7. Explanation: 3 + 4 = 7 and 2020-2021 is irrelevant", "7"),
    ("10 - 3 = 7", "7"),
    ("Between 2020-2021 there were 15", "15"),
    ("-4", "-4"),
    ("no digits here", None),
    # Unicode typesetting from gpt-oss-120b: v1 graded these CORRECT answers as wrong
    ("242\u202f\u2212\u202f280\u202f=\u202f**\u221238**.", "-38"),
    ("336\u202f\u2212\u202f347\u202f=\u202f\u201111.", "-11"),
    ("95\u202f\u00d7\u202f73\u202f=\u202f6\u202f935.", "6935"),
    ("The total is $1\u202f234\u202f567.", "1234567"),
]


def main():
    bad = 0
    for text, want in LETTER_CASES:
        got = extract_letter(text)
        if got != want:
            bad += 1
            print("LETTER FAIL: %r -> %r (want %r)" % (text, got, want))
    for text, want in NUMBER_CASES:
        got = extract_number(text)
        if got != want:
            bad += 1
            print("NUMBER FAIL: %r -> %r (want %r)" % (text, got, want))
    # demonstrate the old bug really existed
    assert old_extract_letter("Let me think. a triangle has three sides, so the answer is B") == "A"
    assert score_answer("The answer is B", "B", "mc_letter") is True
    assert score_answer("", "B", "mc_letter") is False
    assert score_answer("12", "12.0", "numeric") is True
    # v3 regressions found by the audit of the greedy labels
    assert score_answer("Jane saves $28 / $4 per week = 7 weeks.\nSo it takes 7 weeks to reach her goal of $60.", "7", "numeric") is True
    assert score_answer("The result of subtracting 273 from 246 is -27. That is a deficit of 27 units.", "-27", "numeric") is True
    assert score_answer("**H\u2082O**", "h2o", "factual") is True
    assert score_answer("It will take 3 hours 45 minutes for all 40 students.", "225", "numeric") is True
    assert score_answer("\\boxed{5} and then x is 7", "7", "numeric") is False   # an explicit marker is authoritative
    assert score_answer("In 30 days they eat = 240 apples.", "150", "numeric") is False
    print("ALL PASSED" if bad == 0 else "%d FAILED" % bad)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()


# ---- audit 2026-12: the checks above ran only as a script (python3 -m tests.test_collect_common); unittest and pytest
# collected 0 tests from this file, so the graders behind every label were never part of the test suite.
import unittest  # noqa: E402


class TestGraders(unittest.TestCase):
    def test_letter_cases(self):
        for text, want in LETTER_CASES:
            self.assertEqual(extract_letter(text), want, text)

    def test_number_cases(self):
        for text, want in NUMBER_CASES:
            self.assertEqual(extract_number(text), want, text)

    def test_score_answer_regressions(self):
        self.assertEqual(old_extract_letter("Let me think. a triangle has three sides, so the answer is B"), "A")
        self.assertTrue(score_answer("The answer is B", "B", "mc_letter"))
        self.assertFalse(score_answer("", "B", "mc_letter"))
        self.assertTrue(score_answer("12", "12.0", "numeric"))
        self.assertTrue(score_answer("Jane saves $28 / $4 per week = 7 weeks.\nSo it takes 7 weeks to reach her goal of $60.", "7", "numeric"))
        self.assertTrue(score_answer("The result of subtracting 273 from 246 is -27. That is a deficit of 27 units.", "-27", "numeric"))
        self.assertTrue(score_answer("**H₂O**", "h2o", "factual"))
        self.assertTrue(score_answer("It will take 3 hours 45 minutes for all 40 students.", "225", "numeric"))
        self.assertFalse(score_answer("\\boxed{5} and then x is 7", "7", "numeric"))
        self.assertFalse(score_answer("In 30 days they eat = 240 apples.", "150", "numeric"))

    def test_lenient_numeric_grading_is_documented_behaviour(self):
        # The numeric grader accepts ANY candidate final number (primary extraction, the last "... is N" statement, or
        # an H-hours-M-minutes total). The number SHOWN to the user is the primary extraction only. Audit 2026-12:
        # 107 of 1,639 development numeric labels are "correct" while the primary number is wrong; the chat page
        # therefore shows no headline number when the candidates disagree (care_service.chat._ambiguous_number).
        text = "The result of subtracting 273 from 246 is -27. That is a deficit of 27 units."
        self.assertEqual(extract_number(text), "27")
        self.assertTrue(score_answer(text, "-27", "numeric"))
