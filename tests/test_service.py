"""Tests for the FastAPI service (fake router; no Ollama/Groq).  python3 -m unittest tests.test_service -v"""
import json
import os
import tempfile
import time
import unittest

LOG = os.path.join(tempfile.mkdtemp(), "req.jsonl")
os.environ.update({"CARE_LOG": LOG, "CARE_REQUEST_TIMEOUT": "1.5", "CARE_MAX_CONCURRENT": "1", "CARE_QUEUE_WAIT": "0.3",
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
