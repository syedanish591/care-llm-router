"""CARE routing service (FastAPI).

    uvicorn care_service.app:app --host 127.0.0.1 --port 8000

Endpoints
  POST /ask       route one query (small model kept, escalated to Groq, or fallback) -> answer + routing details
  GET  /health    model reachability, circuit breaker, Groq token budget, artifact fingerprint
  GET  /metrics   counters, escalation / kept-local rates, latency percentiles
  GET  /targets   calibrated error targets

Production guards: whole-request timeout, concurrency limit, Groq circuit breaker, rolling 24 h Groq token
budget, JSON-lines request log (query stored as hash unless CARE_LOG_QUERY_TEXT=1), optional API key, and the
artifact fingerprint (model + thresholds md5, scikit-learn version) on every response for version pinning.
Python 3.8 compatible.
"""
import asyncio
import hashlib
import json
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import Body, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field

from . import settings
from .guards import CircuitBreaker, Metrics, TokenBudget
from .chat import CHAT_PAGE, ChatRequest, SuggestRequest, chat_view, friendly_error
from .helper import QuestionHelper, needs_rewrite as needs_suggestion
from care_router.features import parse_free_text


ASK_EXAMPLES = {
    "math": {"summary": "Arithmetic question", "value": {"query": "What is 17 * 23?", "target": 0.15}},
    "word_problem": {"summary": "Word problem", "value": {
        "query": "A shop sells pens at $3 each. Riya buys 4 pens and pays with a $20 note. How much change does she get?",
        "target": 0.15}},
    "fact": {"summary": "Factual question (text answer)", "value": {"query": "What is the capital of Australia?", "target": 0.15}},
    "mcq": {"summary": "Multiple choice (4 options)", "value": {
        "question": "Which planet is known as the red planet?", "options": ["Venus", "Mars", "Jupiter", "Saturn"], "target": 0.15}},
    "mcq_strict": {"summary": "Multiple choice at 10% target + second opinion (goes to the large model)", "value": {
        "question": "Which treaty ended the Thirty Years' War?",
        "options": ["Treaty of Utrecht", "Peace of Westphalia", "Treaty of Versailles", "Treaty of Tordesillas"],
        "target": 0.10, "second_opinion": True}},
}


class AskRequest(BaseModel):
    query: Optional[str] = Field(None, description="Full prompt (plain question, or 4-option MC in the CARE template)")
    question: Optional[str] = Field(None, description="Question text, used with `options` to build an MC prompt")
    options: Optional[List[str]] = Field(None, description="Exactly 4 options for multiple choice")
    target: Optional[float] = Field(None, description="Certified error target on kept answers: 0.10, 0.15 or 0.20")
    answer_type: Optional[str] = Field(None, description="Override for non-MC questions: 'numeric' or 'substring'")
    second_opinion: bool = Field(False, description="For escalated MC, ask a second large model and warn on disagreement")
    use_large: bool = Field(True, description="Allow escalation to the large model")
    fast: bool = Field(False, description="Fast mode: for non-MC questions skip the 3 extra checks; unsure -> large model (own calibrated thresholds)")
    progress_id: Optional[str] = Field(None, max_length=64, description="Optional: poll GET /progress/{progress_id} to see the routing stage while waiting (display only)")


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class AnswerCache(object):
    """Exact-repeat cache: same normalised question + settings -> same routed answer (LRU; kept in memory until CARE
    restarts, or for ttl_s seconds when ttl_s > 0)."""

    def __init__(self, size, ttl_s):
        import collections
        self.size, self.ttl, self.data, self._lock = size, ttl_s, collections.OrderedDict(), threading.Lock()
        self.hits = self.misses = 0

    @staticmethod
    def key(req, use_large):
        from care_router.features import normalize_prompt
        q = req.query if req.query is not None else (req.question or "") + "\n" + "\n".join(req.options or [])
        return (normalize_prompt(q).lower(), req.target, req.answer_type, use_large, req.second_opinion, req.fast)

    def get(self, k):
        if self.size <= 0:
            return None
        with self._lock:
            v = self.data.get(k)
            if v is None or (self.ttl > 0 and time.time() - v[0] > self.ttl):
                self.data.pop(k, None)
                self.misses += 1
                return None
            self.data.move_to_end(k)
            self.hits += 1
            return dict(v[1])

    def put(self, k, res):
        if self.size <= 0 or res.get("decision") not in ("keep_small", "escalate"):
            return                                   # never cache fallbacks / failures
        with self._lock:
            self.data[k] = (time.time(), dict(res))
            self.data.move_to_end(k)
            while len(self.data) > self.size:
                self.data.popitem(last=False)


class Service(object):
    def __init__(self, router, fingerprint=None):
        self.router = router
        self.fingerprint = fingerprint or {}
        self.breaker = CircuitBreaker(settings.BREAKER_FAILURES, settings.BREAKER_COOLDOWN_S)
        self.budget = TokenBudget(settings.GROQ_DAILY_TOKEN_BUDGET)
        self.metrics = Metrics()
        self.slots = threading.BoundedSemaphore(settings.MAX_CONCURRENT)
        self.pool = ThreadPoolExecutor(max(4, settings.MAX_CONCURRENT * 2))
        self._log_lock = threading.Lock()
        for pth in (settings.LOG_PATH, settings.AUDIT_LOG):
            d = os.path.dirname(pth)
            if d:
                os.makedirs(d, exist_ok=True)
        self.warmup_info = None
        self.cache = AnswerCache(settings.CACHE_SIZE, settings.CACHE_TTL_S)
        self.helper = QuestionHelper()
        self.inflight, self._inflight_lock = 0, threading.Lock()   # questions being answered (suggestions wait for none)
        self.progress, self._progress_lock = {}, threading.Lock()

    # -- live progress for the chat page (display only)
    def set_progress(self, pid, stage):
        if not pid:
            return
        now = time.time()
        with self._progress_lock:
            if len(self.progress) > 200:                          # forget entries older than 10 minutes
                for k in [k for k, v in self.progress.items() if now - v["t"] > 600]:
                    self.progress.pop(k, None)
            first = self.progress.get(pid, {}).get("started", now)
            self.progress[pid] = {"stage": stage, "t": now, "started": first}

    # -- Groq guard decisions
    def large_allowed_peek(self):
        """Like large_allowed() but never consumes the circuit breaker's half-open trial (used for the cache key)."""
        if not self.budget.allow():
            return False, "budget"
        return (self.breaker.state() != "open"), None

    def large_allowed(self):
        if not self.budget.allow():
            return False, "Groq daily token budget reached (%d tokens in 24 h)" % self.budget.used()
        if not self.breaker.allow():
            return False, "Groq circuit breaker open: %s" % (self.breaker.reason or "repeated failures")
        return True, None

    def after_route(self, res):
        self.budget.add(res.get("large_tokens"))
        err = str(res.get("large_error") or "")
        if res.get("answered_by") == "large":
            self.breaker.success()
        elif err and "disabled" not in err and "not set" not in err:
            if "daily quota" in err:
                self.breaker.failure(err, cooldown_s=settings.QUOTA_COOLDOWN_S)
            else:
                self.breaker.failure(err)
        else:
            self.breaker.release()

    def log(self, rid, req, res, latency, error=None):
        q = req.query if req.query is not None else (req.question or "")
        rec = {"ts": round(time.time(), 3), "request_id": rid, "query_sha256": hashlib.sha256(q.encode("utf-8")).hexdigest()[:16],
               "query_chars": len(q), "latency_s": round(latency, 3), "error": error,
               "model_fingerprint": self.fingerprint.get("id")}
        if settings.LOG_QUERY_TEXT:
            rec["query"] = q
            rec["options"] = req.options
        if res:
            for k in ("format", "target", "lane", "decision", "answered_by", "risk_stage1", "risk_stage2", "risk_calibrated",
                      "composite", "threshold", "small_calls", "novel_query", "similarity", "fast_mode", "cached", "uncertain", "warning",
                      "large_error", "small_error", "large_tokens", "large_cached", "timings", "router_version"):
                rec[k] = res.get(k)
        line = json.dumps(rec, default=str)
        with self._log_lock:
            with open(settings.LOG_PATH, "a") as fh:
                fh.write(line + "\n")

    # -- shadow audit: re-check a random share of KEPT local answers with the large model (proxy label for monitoring)
    def maybe_audit(self, rid, req, res):
        import random
        if settings.AUDIT_RATE <= 0 or res.get("decision") != "keep_small" or res.get("cached"):
            return
        if res.get("format") not in ("mc", "nonmc") or random.random() >= settings.AUDIT_RATE:
            return
        ok, _ = self.large_allowed_peek()
        if not ok or not self.router.large.available():
            return
        self.pool.submit(self._audit, rid, req, dict(res))

    def _audit(self, rid, req, res):
        from care_collect import common as cc
        from care_router.features import answer_type_of, build_prompt, normalize_prompt
        try:
            prompt = normalize_prompt(req.query if req.query is not None else build_prompt(req.question, req.options))
            fmt = "mc_letter" if res["format"] == "mc" else (req.answer_type or answer_type_of(prompt))
            if fmt == "substring":
                return                                   # text answers need a judge; not audited
            text, _lat, ex = self.router.large.answer(prompt)
            self.budget.add((ex.get("large_prompt_tokens") or 0) + (ex.get("large_completion_tokens") or 0))
            big = cc.parse_answer(text, fmt)
            small = res.get("answer")
            if big is None or small is None:
                return
            if fmt == "numeric":
                try:
                    wrong = int(abs(float(small) - float(big)) > 1e-6)
                except ValueError:
                    wrong = int(str(small).strip() != str(big).strip())
            else:
                wrong = int(str(small).strip().upper() != str(big).strip().upper())
            rec = {"ts": round(time.time(), 3), "request_id": rid, "format": res["format"], "target": res.get("target"),
                   "fast_mode": bool(res.get("fast_mode")), "composite": res.get("risk_stage1") if res.get("fast_mode") else res.get("composite"),
                   "proxy_wrong": wrong, "model_fingerprint": self.fingerprint.get("id")}
            with self._log_lock:
                with open(settings.AUDIT_LOG, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
        except Exception:
            pass

    @staticmethod
    def read_jsonl(path, max_bytes=4 << 20):
        if not os.path.exists(path):
            return []
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - max_bytes))
            lines = fh.read().decode("utf-8", "ignore").splitlines()
        out = []
        for ln in lines[1 if size > max_bytes else 0:]:
            try:
                out.append(json.loads(ln))
            except ValueError:
                pass
        return out

    def run_route(self, req, use_large):
        """Runs in a worker thread; holds a concurrency slot for the whole routing, even if the client timed out."""
        from care_router import progress
        pid = getattr(req, "progress_id", None)
        progress.set_listener((lambda stage: self.set_progress(pid, stage)) if pid else None)
        try:
            return self.router.route(query=req.query, question=req.question, options=req.options, target=req.target,
                                     answer_type=req.answer_type, use_large=use_large,
                                     second_opinion=req.second_opinion, fast=req.fast)
        finally:
            progress.set_listener(None)
            self.set_progress(pid, "done")
            self.slots.release()


def create_app(router=None, artifact_dir=None, warmup=True):
    """App factory. Pass `router` (e.g. a fake) for tests; otherwise artifacts are loaded at start-up."""
    state = {}

    @asynccontextmanager
    async def lifespan(app):
        if router is not None:
            r, fp = router, {"id": "injected"}
        else:
            from care_router import CareRouter
            d = artifact_dir or settings.ARTIFACT_DIR
            r = CareRouter.load(d)
            fp = {"model_md5": _md5(os.path.join(d, "care_model.joblib")),
                  "thresholds_md5": _md5(os.path.join(d, "care_thresholds.json")),
                  "sklearn_version": r.art.get("sklearn_version"), "router_version": r.version}
            fp["id"] = "%s-%s-%s" % (r.version, fp["model_md5"][:8], fp["thresholds_md5"][:8])
        svc = Service(r, fp)
        if warmup and hasattr(r, "warmup"):
            svc.warmup_info = await asyncio.get_event_loop().run_in_executor(svc.pool, r.warmup)
        state["svc"] = svc
        warm_task = None
        if warmup and settings.KEEP_WARM_S > 0 and hasattr(r, "warmup"):
            async def keep_warm():
                while True:
                    await asyncio.sleep(settings.KEEP_WARM_S)
                    try:
                        await asyncio.get_event_loop().run_in_executor(svc.pool, r.warmup)
                    except Exception:
                        pass
            warm_task = asyncio.ensure_future(keep_warm())
        yield
        if warm_task:
            warm_task.cancel()
        svc.pool.shutdown(wait=False)

    app = FastAPI(title="CARE router", version="4.0.0", lifespan=lifespan,
                  description="Calibrated, risk-controlled escalation from a local small model to a large model.")
    # Reject requests whose Host header is not this computer: a web page cannot reach the local API through DNS rebinding
    # (which could spend the Groq quota or read /metrics and /monitor). Override with CARE_ALLOWED_HOSTS.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.ALLOWED_HOSTS)
    # Libraries the chat page uses to format answers (Markdown, maths, HTML sanitiser), bundled so it works offline.
    app.mount("/static", StaticFiles(directory=os.path.join(os.path.dirname(os.path.abspath(__file__)), "static"),
                                     check_dir=False), name="static")

    def svc():
        return state["svc"]

    def check_key(x_api_key):
        if settings.API_KEY and x_api_key != settings.API_KEY:
            raise HTTPException(status_code=401, detail="missing or wrong X-API-Key")

    async def handle(req):
        """Shared by /ask and /chat: guards, routing in a worker thread, logging, metrics."""
        s = svc()
        with s._inflight_lock:
            s.inflight += 1
        try:
            return await _handle(req)
        finally:
            with s._inflight_lock:
                s.inflight -= 1

    async def _handle(req):
        s = svc()
        rid = uuid.uuid4().hex[:12]
        t0 = time.time()
        text = req.query if req.query is not None else req.question
        if text is None or not str(text).strip():
            raise HTTPException(status_code=422, detail="provide a non-empty 'query' or 'question'")
        if len(text) > settings.MAX_QUERY_CHARS:
            raise HTTPException(status_code=413, detail="query longer than %d characters" % settings.MAX_QUERY_CHARS)
        loop = asyncio.get_event_loop()
        allowed0, _ = s.large_allowed_peek()
        ck = s.cache.key(req, req.use_large and allowed0)
        hit = s.cache.get(ck)
        if hit is not None:
            lat = time.time() - t0
            hit.update(request_id=rid, model_fingerprint=s.fingerprint.get("id"), latency_s=round(lat, 3), cached=True)
            s.metrics.record(hit, lat, event="cache_hits")
            s.log(rid, req, hit, lat, error=None)
            return hit
        s.set_progress(getattr(req, "progress_id", None), "waiting")
        got = await loop.run_in_executor(s.pool, lambda: s.slots.acquire(timeout=settings.QUEUE_WAIT_S))
        if not got:
            s.metrics.record(event="rejected_busy")
            s.log(rid, req, None, time.time() - t0, error="busy")
            raise HTTPException(status_code=503, detail="router busy, retry shortly", headers={"Retry-After": "10"})
        allowed, why = s.large_allowed()
        use_large = req.use_large and allowed
        fut = loop.run_in_executor(s.pool, s.run_route, req, use_large)
        try:
            res = await asyncio.wait_for(asyncio.shield(fut), timeout=settings.REQUEST_TIMEOUT_S)
        except asyncio.TimeoutError:
            s.metrics.record(latency=time.time() - t0, event="timeouts")
            s.log(rid, req, None, time.time() - t0, error="timeout")
            return JSONResponse(status_code=504, content={"request_id": rid, "detail": "routing exceeded %.0f s" % settings.REQUEST_TIMEOUT_S})
        except ValueError as e:
            s.metrics.record(latency=time.time() - t0, event="invalid_requests")
            s.log(rid, req, None, time.time() - t0, error="invalid: %s" % e)
            raise HTTPException(status_code=422, detail=str(e))
        except Exception as e:                                # never leak a stack trace to the client
            s.metrics.record(latency=time.time() - t0, event="internal_errors")
            s.log(rid, req, None, time.time() - t0, error="internal: %s: %s" % (type(e).__name__, str(e)[:200]))
            return JSONResponse(status_code=500, content={"request_id": rid, "detail": "internal error"})
        if why and req.use_large and res.get("decision") in ("fallback_small", "unavailable"):
            res["large_error"] = why
        s.after_route(res)
        if use_large == (req.use_large and allowed0):
            s.cache.put(ck, res)
        s.maybe_audit(rid, req, res)
        lat = time.time() - t0
        s.metrics.record(res, lat)
        s.log(rid, req, res, lat)
        out = dict(res)
        out.update(request_id=rid, model_fingerprint=s.fingerprint.get("id"), latency_s=round(lat, 3))
        return out

    @app.post("/ask", summary="Route one query (developer API)")
    async def ask(req: AskRequest = Body(..., openapi_examples=ASK_EXAMPLES),
                  x_api_key: Optional[str] = Header(None, description="Only needed if the service was started with CARE_API_KEY")):
        check_key(x_api_key)
        return await handle(req)

    @app.post("/chat", summary="Simple chat: type anything, CARE detects the question type")
    async def chat(req: ChatRequest, x_api_key: Optional[str] = Header(None)):
        check_key(x_api_key)
        if not req.message or not req.message.strip():
            raise HTTPException(status_code=422, detail="Please type a question.")
        prompt, kind, _q, opts = parse_free_text(req.message)
        ask_req = AskRequest(query=prompt, target=req.target,
                             answer_type={"numeric": "numeric", "text": "substring"}.get(kind),
                             second_opinion=(kind == "mc"), use_large=not req.local_only, fast=req.fast, progress_id=req.progress_id)
        try:
            out = await handle(ask_req)
        except HTTPException as e:
            return JSONResponse(status_code=e.status_code, content={"error": friendly_error(e.status_code, e.detail)})
        if isinstance(out, JSONResponse):
            code = out.status_code
            return JSONResponse(status_code=code, content={"error": friendly_error(code, None)})
        return chat_view(out, kind, opts, question=_q)

    @app.post("/suggest", summary="Chat page: a complete question to offer for a short or misspelt message (never applied automatically)")
    async def suggest(req: SuggestRequest, x_api_key: Optional[str] = Header(None)):
        check_key(x_api_key)
        m = (req.message or "").strip()
        if not settings.SUGGEST or not m:
            return {"suggestion": None}
        _p, kind, _q, _o = parse_free_text(m)
        if kind != "text" or not needs_suggestion(m):
            return {"suggestion": None}                 # maths, multiple choice and clear questions get none
        s = svc()
        if s.inflight > 0:
            return {"suggestion": None, "busy": True}   # the local model is answering a question; never slow it down
        sug = await asyncio.get_event_loop().run_in_executor(s.pool, s.helper.suggest, m)
        return {"suggestion": sug}

    @app.get("/progress/{progress_id}", summary="Routing stage of a request that sent this progress_id (display only)")
    async def progress_of(progress_id: str, x_api_key: Optional[str] = Header(None)):
        check_key(x_api_key)
        p = svc().progress.get(progress_id)
        if p is None:
            return {"stage": "unknown"}
        return {"stage": p["stage"], "elapsed_s": round(time.time() - p["started"], 1)}

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def home():
        return CHAT_PAGE

    @app.get("/health")
    async def health(x_api_key: Optional[str] = Header(None)):
        check_key(x_api_key)
        s = svc()
        h = await asyncio.get_event_loop().run_in_executor(s.pool, s.router.health)
        h.update(groq_circuit=s.breaker.info(), groq_tokens_24h=s.budget.used(),
                 groq_daily_budget=settings.GROQ_DAILY_TOKEN_BUDGET, fingerprint=s.fingerprint, warmup=s.warmup_info,
                 status="ok" if h.get("small_model") else "degraded")
        return h

    @app.get("/monitor", summary="Drift status and shadow-audit estimate of the kept-answer error")
    async def monitor(x_api_key: Optional[str] = Header(None)):
        check_key(x_api_key)
        s = svc()
        from care_router.monitor import audit_report, drift_report
        art = getattr(s.router, "art", {}) or {}
        logs = s.read_jsonl(settings.LOG_PATH)
        audits = s.read_jsonl(settings.AUDIT_LOG)
        th = getattr(s.router, "th", {}) or {}
        return {"drift": drift_report(logs, art, settings.MONITOR_WINDOW), "audit": audit_report(audits, th),
                "audit_rate": settings.AUDIT_RATE, "fingerprint": s.fingerprint}

    @app.get("/metrics")
    async def metrics(x_api_key: Optional[str] = Header(None)):
        check_key(x_api_key)
        s = svc()
        m = s.metrics.snapshot()
        m.update(groq_tokens_24h=s.budget.used(), groq_circuit=s.breaker.info()["state"],
                 cache={"hits": s.cache.hits, "misses": s.cache.misses, "entries": len(s.cache.data)},
                 remembered_large_answers=getattr(getattr(s.router, "large", None), "memo_hits", None))
        return m

    @app.get("/targets")
    async def targets():
        return {"targets": svc().router.targets(), "default": __import__("care_router.config", fromlist=["x"]).DEFAULT_TARGET}

    return app


app = create_app() if os.environ.get("CARE_NO_AUTOAPP") != "1" else None
