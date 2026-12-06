"""Tests for the FastAPI service (fake router; no Ollama/Groq).  python3 -m unittest tests.test_service -v"""
import json
import os
import tempfile
import time
import unittest

LOG = os.path.join(tempfile.mkdtemp(), "req.jsonl")
os.environ.update({"CARE_ALLOWED_HOSTS": "127.0.0.1,localhost,testserver", "CARE_LOG": LOG, "CARE_REQUEST_TIMEOUT": "1.5", "CARE_MAX_CONCURRENT": "1", "CARE_QUEUE_WAIT": "0.3",
                   "CARE_BREAKER_FAILURES": "2", "CARE_BREAKER_COOLDOWN": "60", "CARE_NO_AUTOAPP": "1"})

from fastapi.testclient import TestClient  # noqa: E402

from care_service import settings  # noqa: E402
from care_service.app import create_app  # noqa: E402
from care_service.guards import CircuitBreaker, TokenBudget  # noqa: E402


class FakeRouter(object):
    version = "test"

    def __init__(self):
        self.calls, self.mode, self.sleep = [], "keep", 0

    def targets(self):
        return [0.1, 0.15, 0.2]

    def health(self):
        return {"small_model": True, "large_model_key": True, "router_version": "test", "targets": self.targets()}

    def warmup(self):
        return {"small_model_ready": True, "seconds": 0}

    def route(self, query=None, question=None, options=None, target=None, answer_type=None, use_large=True, second_opinion=False,
              fast=False):
        self.calls.append({"query": query, "use_large": use_large, "target": target, "answer_type": answer_type,
                           "second_opinion": second_opinion, "fast": fast})
        if self.sleep:
            time.sleep(self.sleep)
        if target is not None and target not in (0.1, 0.15, 0.2):
            raise ValueError("target not calibrated")
        if self.mode == "boom":
            raise RuntimeError("bug")
        if self.mode == "large_fail":
            return {"decision": "fallback_small", "answered_by": "small", "answer": "4", "format": "nonmc", "lane": "full -> escalate",
                    "large_error": "Groq HTTP 503" if use_large else "large model disabled for this request", "uncertain": True}
        if self.mode == "mc":
            return {"decision": "keep_small", "answered_by": "small", "answer": "B", "answer_text": "B", "format": "mc",
                    "lane": "fast_keep", "small_calls": 2}
        if self.mode == "large_memo":
            return {"decision": "escalate", "answered_by": "large", "answer": "Canberra", "answer_text": "Canberra", "format": "nonmc",
                    "lane": "full -> escalate", "large_tokens": 0, "large_cached": True}
        if self.mode == "large":
            return {"decision": "escalate", "answered_by": "large", "answer": "4", "format": "nonmc", "lane": "full -> escalate",
                    "large_tokens": 1200}
        return {"decision": "keep_small", "answered_by": "small", "answer": "4", "format": "nonmc", "lane": "fast_keep", "small_calls": 1}


class TestService(unittest.TestCase):
    def setUp(self):
        self.r = FakeRouter()
        self.c = TestClient(create_app(router=self.r))
        self.c.__enter__()

    def tearDown(self):
        self.c.__exit__(None, None, None)

    def test_ask_and_log(self):
        res = self.c.post("/ask", json={"query": "What is 2+2?", "target": 0.15})
        self.assertEqual(res.status_code, 200)
        b = res.json()
        self.assertEqual(b["answer"], "4")
        self.assertIn("request_id", b)
        self.assertEqual(b["model_fingerprint"], "injected")
        with open(LOG) as fh:
            last = json.loads(fh.read().strip().split("\n")[-1])
        self.assertEqual(last["request_id"], b["request_id"])
        self.assertNotIn("query", last)                       # privacy: only hash + length by default
        self.assertEqual(last["query_chars"], len("What is 2+2?"))

    def test_validation(self):
        self.assertEqual(self.c.post("/ask", json={}).status_code, 422)
        self.assertEqual(self.c.post("/ask", json={"query": "   "}).status_code, 422)
        self.assertEqual(self.c.post("/ask", json={"query": "x", "target": 0.3}).status_code, 422)
        self.assertEqual(self.c.post("/ask", json={"query": "x" * (settings.MAX_QUERY_CHARS + 1)}).status_code, 413)

    def test_timeout_returns_504(self):
        self.r.sleep = 2.5
        res = self.c.post("/ask", json={"query": "slow"})
        self.assertEqual(res.status_code, 504)
        time.sleep(1.2)                                        # let the worker finish and free the slot

    def test_busy_returns_503(self):
        import threading
        self.r.sleep = 1.0
        t = threading.Thread(target=lambda: self.c.post("/ask", json={"query": "first"}))
        t.start()
        time.sleep(0.2)
        self.r.sleep = 0
        res = self.c.post("/ask", json={"query": "second"})
        t.join()
        self.assertEqual(res.status_code, 503)

    def test_internal_error_is_500_without_trace(self):
        self.r.mode = "boom"
        res = self.c.post("/ask", json={"query": "x"})
        self.assertEqual(res.status_code, 500)
        self.assertNotIn("bug", res.text)

    def test_breaker_opens_and_disables_large(self):
        self.r.mode = "large_fail"
        for _ in range(2):
            self.c.post("/ask", json={"query": "q"})
        h = self.c.get("/health").json()
        self.assertEqual(h["groq_circuit"]["state"], "open")
        self.c.post("/ask", json={"query": "q"})
        self.assertFalse(self.r.calls[-1]["use_large"])        # breaker open -> router told not to call Groq

    def test_token_budget_counts(self):
        self.r.mode = "large"
        self.c.post("/ask", json={"query": "q"})
        self.assertEqual(self.c.get("/metrics").json()["groq_tokens_24h"], 1200)

    def test_health_metrics_targets(self):
        self.c.post("/ask", json={"query": "q"})
        self.assertEqual(self.c.get("/health").json()["status"], "ok")
        m = self.c.get("/metrics").json()
        self.assertEqual(m["counts"]["decision_keep_small"], 1)
        self.assertEqual(m["kept_local_rate"], 1.0)
        self.assertEqual(self.c.get("/targets").json()["targets"], [0.1, 0.15, 0.2])

    def test_api_key(self):
        settings.API_KEY = "secret"
        try:
            self.assertEqual(self.c.post("/ask", json={"query": "q"}).status_code, 401)
            self.assertEqual(self.c.post("/ask", json={"query": "q"}, headers={"X-API-Key": "secret"}).status_code, 200)
        finally:
            settings.API_KEY = None


    # ---------------- host check (DNS-rebinding guard)
    def test_unknown_host_is_rejected(self):
        self.assertEqual(self.c.get("/targets").status_code, 200)
        self.assertEqual(self.c.get("/targets", headers={"host": "attacker.example"}).status_code, 400)
        self.assertEqual(self.c.post("/chat", json={"message": "What is 2+2?"}, headers={"host": "evil.test"}).status_code, 400)

    # ---------------- formatted answers
    def test_bundled_formatting_libraries_are_served(self):
        for path in ("/static/vendor/marked.min.js", "/static/vendor/purify.min.js", "/static/vendor/katex/katex.min.js",
                     "/static/vendor/katex/katex.min.css", "/static/vendor/katex/fonts/KaTeX_Main-Regular.woff2"):
            self.assertEqual(self.c.get(path).status_code, 200, path)
        page = self.c.get("/").text
        self.assertIn("/static/vendor/marked.min.js", page)
        self.assertNotIn("cdn.", page)                                       # nothing is fetched from the internet

    def test_chat_layout_per_question_type(self):
        from care_service.chat import chat_view
        long_md = "## Gradient descent\n\nUpdate \\(\\theta\\):\n\n- step one\n- step two\n" + "More detail. " * 60
        v = chat_view({"decision": "escalate", "answer": long_md, "answer_text": long_md, "answered_by": "large"}, "text", None,
                      question="explain gradient descent")
        self.assertEqual(v["layout"], "long")
        self.assertEqual(v["body"], long_md)
        self.assertFalse(v["reply"].startswith("#"))                         # never a title as the one-line answer
        v = chat_view({"decision": "keep_small", "answer": "The capital is Delhi. More.", "answer_text": "The capital is Delhi. More.",
                       "answered_by": "small"}, "text", None, question="What is the capital of India")
        self.assertEqual((v["layout"], v["reply"], v["body_label"]), ("short", "The capital is Delhi.", "Full answer"))
        v = chat_view({"decision": "keep_small", "answer": "8", "answer_text": "4 x $3 = $12, so $20 - $12 = $8.", "answered_by": "small"},
                      "numeric", None, question="change?")
        self.assertEqual((v["layout"], v["reply"], v["body_label"]), ("short", "8", "Working"))
        v = chat_view({"decision": "keep_small", "answer": "B", "answer_text": "B", "answered_by": "small"}, "mc",
                      ["Venus", "Mars", "Jupiter", "Saturn"], question="red planet?")
        self.assertEqual(v["choice"], {"letter": "B", "text": "Mars"})
        self.assertIsNone(v["body"])

    # ---------------- live progress (display only)
    def test_progress_is_reported_and_does_not_change_the_answer(self):
        from care_router import progress
        seen = []
        orig = self.r.route

        def route(*a, **k):
            seen.append(getattr(progress._local, "fn", None) is not None)
            progress.emit("answering")
            return orig(*a, **k)
        self.r.route = route
        d = self.c.post("/chat", json={"message": "What is 2+2?", "progress_id": "p-1"}).json()
        self.assertEqual(d["reply"], "4")
        self.assertEqual(self.c.get("/progress/p-1").json()["stage"], "done")
        self.assertEqual(self.c.get("/progress/never-sent").json()["stage"], "unknown")
        d2 = self.c.post("/chat", json={"message": "What is 3+3?"}).json()      # no progress_id: no listener
        self.assertEqual(d2["reply"], "4")
        self.assertEqual(seen, [True, False])

    # ---------------- simple chat front-end
    def test_home_page(self):
        r = self.c.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("CARE Chat", r.text)

    def test_chat_detects_multiple_choice(self):
        self.r.mode = "mc"
        r = self.c.post("/chat", json={"message": "Which planet is red?\na) Venus\nb) Mars\nc) Jupiter\nd) Saturn"})
        d = r.json()
        self.assertEqual(r.status_code, 200)
        self.assertEqual(d["reply"], "B) Mars")
        self.assertEqual(d["question_type"], "Multiple choice")
        sent = self.r.calls[-1]
        self.assertTrue(sent["query"].endswith("Answer with only the letter (A, B, C, or D)."))
        self.assertTrue(sent["second_opinion"])

    def test_chat_detects_number_and_text(self):
        d = self.c.post("/chat", json={"message": "What is 2+2?", "target": 0.2}).json()
        self.assertEqual(d["question_type"], "Math / number")
        self.assertEqual(self.r.calls[-1]["answer_type"], "numeric")
        self.assertEqual(self.r.calls[-1]["target"], 0.2)
        self.c.post("/chat", json={"message": "Who wrote Hamlet?"})
        self.assertEqual(self.r.calls[-1]["answer_type"], "substring")

    def test_chat_friendly_errors(self):
        r = self.c.post("/chat", json={"message": "   "})
        self.assertEqual(r.status_code, 422)
        r = self.c.post("/chat", json={"message": "hi", "target": 0.3})
        self.assertIn("error", r.json())


    def test_cache_returns_repeat_instantly(self):
        self.c.post("/ask", json={"query": "What is 3+3?", "target": 0.15})
        n = len(self.r.calls)
        b = self.c.post("/ask", json={"query": "  what is 3+3? ", "target": 0.15}).json()
        self.assertTrue(b.get("cached"))
        self.assertEqual(len(self.r.calls), n)                 # router not called again
        self.assertEqual(self.c.get("/metrics").json()["cache"]["hits"], 1)

    def test_cache_skips_fallbacks(self):
        self.r.mode = "large_fail"
        self.c.post("/ask", json={"query": "q1"})
        self.c.post("/ask", json={"query": "q1"})
        self.assertEqual(len(self.r.calls), 2)

    def test_chat_fast_flag_passed(self):
        self.c.post("/chat", json={"message": "What is 9*9?"})
        self.assertTrue(self.r.calls[-1]["fast"])                # chat default: Fast replies on
        self.c.post("/chat", json={"message": "What is 9*8?", "fast": False})
        self.assertFalse(self.r.calls[-1]["fast"])


    def test_chat_keep_on_my_computer(self):
        self.c.post("/chat", json={"message": "What is 7*6?"})
        self.assertTrue(self.r.calls[-1]["use_large"])                  # default: the large model may be used
        self.r.mode = "large_fail"
        d = self.c.post("/chat", json={"message": "What is 7*7?", "local_only": True}).json()
        self.assertFalse(self.r.calls[-1]["use_large"])
        self.assertTrue(d["local_only"])
        self.assertTrue(any("Kept on your computer at your request" in n for n in d["notes"]))
        self.assertTrue(any("not covered by the error guarantee" in n for n in d["notes"]))
        self.assertNotIn("unavailable", " ".join(d["notes"]))
        self.assertIn("you chose to keep this question on your computer", d["why"])
        self.assertEqual(self.c.get("/metrics").json()["groq_circuit"], "closed")   # not counted as a Groq failure

    def test_chat_keep_on_my_computer_unsupported(self):
        from care_service.chat import chat_view
        v = chat_view({"decision": "unavailable", "answered_by": None, "lane": "skip_small (multiple choice not in 4-option form)",
                       "large_error": "large model disabled for this request"}, "unsupported_mc", ["a", "b", "c"])
        self.assertIn("Keep on my computer", v["reply"])
        self.assertNotIn("Groq", v["reply"])

    def test_suggestions_are_offered_never_applied(self):
        from unittest import mock
        from care_service.helper import QuestionHelper
        with mock.patch.object(QuestionHelper, "_call", return_value="What is the capital of Australia?") as call:
            d = self.c.post("/suggest", json={"message": "capital of australia"}).json()
            self.assertEqual(d["suggestion"], "What is the capital of Australia?")
            self.c.post("/chat", json={"message": "capital of australia"})
            self.assertIn("capital of australia", self.r.calls[-1]["query"])          # what the user sent is what is routed
            self.assertNotIn("What is the capital", self.r.calls[-1]["query"])
            n = call.call_count
            for m in ("Who wrote Hamlet?", "What is 2+2?", "Which planet?\nA) Venus\nB) Mars\nC) Jupiter\nD) Saturn", "   "):
                self.assertIsNone(self.c.post("/suggest", json={"message": m}).json()["suggestion"], m)
            self.assertEqual(call.call_count, n)                                    # no model call for these
            with mock.patch.object(settings, "SUGGEST", False):
                self.assertIsNone(self.c.post("/suggest", json={"message": "speed of light"}).json()["suggestion"])
        self.assertEqual(self.c.post("/suggest", json={"message": "x" * 501}).status_code, 422)

    def test_no_suggestion_while_a_question_is_answered(self):
        import threading
        from unittest import mock
        from care_service.helper import QuestionHelper
        self.r.sleep = 0.8
        t = threading.Thread(target=lambda: self.c.post("/chat", json={"message": "What is 5*5?"}))
        t.start()
        time.sleep(0.3)
        with mock.patch.object(QuestionHelper, "_call", return_value="What is the speed of light?") as call:
            d = self.c.post("/suggest", json={"message": "speed of light"}).json()
        t.join()
        self.assertTrue(d.get("busy"))
        self.assertIsNone(d["suggestion"])
        self.assertEqual(call.call_count, 0)

    def test_chat_remembered_large_answer(self):
        self.r.mode = "large_memo"
        d = self.c.post("/chat", json={"message": "What is the capital of Australia?"}).json()
        self.assertTrue(d["remembered"])
        self.r.mode = "large"
        d = self.c.post("/chat", json={"message": "What is the capital of Peru?"}).json()
        self.assertFalse(d["remembered"])
        d = self.c.post("/chat", json={"message": "What is the capital of Peru?"}).json()
        self.assertTrue(d["cached"] and d["remembered"])                # a repeat of a large-model answer

    def test_cache_keeps_answers_until_restart(self):
        from care_service.app import AnswerCache
        c = AnswerCache(5, 0)
        c.put("k", {"decision": "keep_small", "answer": "4"})
        time.sleep(0.01)
        self.assertEqual(c.get("k")["answer"], "4")
        c = AnswerCache(5, 0.001)
        c.put("k", {"decision": "keep_small", "answer": "4"})
        time.sleep(0.01)
        self.assertIsNone(c.get("k"))

    def test_monitor_endpoint(self):
        self.c.post("/ask", json={"query": "q"})
        m = self.c.get("/monitor").json()
        self.assertIn("drift", m)
        self.assertIn("audit", m)


class TestGuards(unittest.TestCase):
    def test_breaker_half_open_single_trial_and_release(self):
        now = [0.0]
        b = CircuitBreaker(2, 10, clock=lambda: now[0])
        b.failure("x"); b.failure("x")
        self.assertFalse(b.allow())
        now[0] = 11
        self.assertTrue(b.allow())                             # one trial
        self.assertFalse(b.allow())
        b.release()                                            # trial request never used Groq
        self.assertTrue(b.allow())
        b.success()
        self.assertEqual(b.state(), "closed")

    def test_budget_rolls_over(self):
        now = [0.0]
        t = TokenBudget(1000, clock=lambda: now[0])
        t.add(900); self.assertTrue(t.allow())
        t.add(200); self.assertFalse(t.allow())
        now[0] = 86401
        self.assertTrue(t.allow())


if __name__ == "__main__":
    unittest.main()
