"""Model clients. The small-model client deliberately reuses the collection scripts' functions so that prompts,
decoding settings and answer parsing are identical to the calibration data. The large-model client sends the same
request body as the calibration run (model + messages, default sampling) but with BOUNDED waiting, so a serving
request can never hang on Groq rate limits."""
import collections
import os
import re
import threading
import time

import requests

from care_collect import common as cc                       # greedy call + log-prob features + parsers
from care_collect.perm import parse_q, build, ask      # option-order shifts + greedy re-ask (same settings as care_perm.py)
from care_collect.optscore import letter_probs         # one-token letter probabilities (same settings as care_optscore.py)
from care_collect.selfcons import key as sc_key        # answer normalisation used for self-consistency

from . import config


class SmallModelError(RuntimeError):
    """The local small model could not be reached or failed to answer."""


class LargeModelUnavailable(RuntimeError):
    """The large model cannot be used for this request (no key, bad key, quota, outage, timeout)."""


class SmallModelClient(object):
    """Phi-3-mini through the local Ollama server."""

    def health(self):
        try:
            r = requests.get(cc.OLLAMA_URL.replace("/api/generate", "/api/tags"), timeout=5)
            return bool(r.ok and any(m.get("name", "").startswith(cc.OLLAMA_MODEL) for m in r.json().get("models", [])))
        except Exception:
            return False

    def greedy(self, prompt):
        """-> (text, latency_s, extras). Raises SmallModelError if Ollama is unreachable.
        A looping or empty generation is NOT an error: it returns ("", ..., {"small_loop": 1}) / empty text."""
        text, lat, ex = cc.call_small_model(prompt, retries=config.SMALL_RETRIES)
        err = str(ex.get("small_error") or "")
        if err and not ex.get("small_loop") and not err.startswith("empty response"):
            raise SmallModelError(err[:200])
        return text, lat, ex

    def sample(self, prompt, seed, num_predict=768):
        """One sampled answer. num_predict: 768 for numeric answers; config.TEXT_SAMPLE_TOKENS for text (A7.1)."""
        payload = {"model": cc.OLLAMA_MODEL, "prompt": prompt, "stream": False,
                   "options": {"temperature": config.SC_TEMPERATURE, "seed": seed, "num_predict": int(num_predict)}}
        try:
            r = requests.post(cc.OLLAMA_URL, json=payload, timeout=config.SMALL_TIMEOUT_S)
            if r.status_code >= 400 and "repeat limit" in r.text:
                return ""                       # looping sample counts as unparsed (as in care_selfcons.py)
            r.raise_for_status()
            return r.json().get("response", "")
        except Exception as e:
            raise SmallModelError("sample failed: %s" % type(e).__name__)

    def short(self, prompt, seed=None):
        """A9: one short answer (temperature 0 when seed is None, else sampled at SC_TEMPERATURE)."""
        o = {"temperature": 0.0 if seed is None else config.SC_TEMPERATURE, "num_predict": config.SHORT_TOKENS}
        if seed is not None:
            o["seed"] = seed
        try:
            r = requests.post(cc.OLLAMA_URL, json={"model": cc.OLLAMA_MODEL, "prompt": prompt + config.SHORT_SUFFIX, "stream": False,
                                                   "options": o}, timeout=config.SMALL_TIMEOUT_S)
            r.raise_for_status()
            return r.json().get("response", "").strip()
        except Exception as e:
            raise SmallModelError("short answer failed: %s" % type(e).__name__)

    def shifted_answer(self, prompt, shift):
        """Greedy answer with options cyclically shifted -> (raw text, order, original options)."""
        stem, opts, tail = parse_q(prompt)
        p, order = build(stem, opts, tail, shift)
        out = ask(p)
        if out is None:
            raise SmallModelError("permutation call failed")
        return out, order, opts

    def letter_probs(self, prompt, shift):
        """-> list of 4 probabilities for ORIGINAL options A..D under the given shift."""
        stem, opts, tail = parse_q(prompt)
        p, order = build(stem, opts, tail, shift)
        pr = letter_probs(p)
        if pr is None:
            raise SmallModelError("option-scoring call failed")
        orig = [0.0] * 4
        for j in range(4):
            orig[order[j]] = pr["ABCD"[j]]
        return orig

    @staticmethod
    def key(text, fmt):
        return sc_key(text, fmt)


class LargeModelClient(object):
    """gpt-oss-120b on Groq (GROQ_API_KEY must be set in the environment)."""

    def __init__(self, max_wait_s=None, read_timeout_s=None):
        self.max_wait_s = config.LARGE_MAX_RATE_WAIT_S if max_wait_s is None else max_wait_s
        self.read_timeout_s = config.LARGE_TIMEOUT_S if read_timeout_s is None else read_timeout_s
        self._http = requests.Session()                  # keeps the TLS connection to Groq open between requests
        # Remembered large-model answers: in memory only, so they are gone when CARE restarts (never written to disk).
        self._memo, self._memo_lock = collections.OrderedDict(), threading.Lock()
        self.memo_size = int(os.environ.get("CARE_REMEMBER_LARGE", "1000"))   # 0 = do not remember
        self.memo_hits = 0

    def _memo_get(self, k):
        if self.memo_size <= 0:
            return None
        with self._memo_lock:
            v = self._memo.get(k)
            if v is not None:
                self._memo.move_to_end(k)
                self.memo_hits += 1
            return v

    def _memo_put(self, k, v):
        if self.memo_size <= 0:
            return
        with self._memo_lock:
            self._memo[k] = v
            self._memo.move_to_end(k)
            while len(self._memo) > self.memo_size:
                self._memo.popitem(last=False)

    def forget(self):
        """Drop every remembered answer (same effect as a restart)."""
        with self._memo_lock:
            self._memo.clear()

    def available(self):
        return bool(os.environ.get("GROQ_API_KEY"))

    def _post(self, body):
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise LargeModelUnavailable("GROQ_API_KEY not set")
        last = "unknown"
        for attempt in range(2):
            try:
                r = self._http.post(cc.GROQ_URL, headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
                                  json=body, timeout=(10, self.read_timeout_s))
            except requests.exceptions.RequestException as e:
                last = "%s" % type(e).__name__
                time.sleep(1)
                continue
            if r.status_code in (401, 403):
                raise LargeModelUnavailable("Groq rejected the API key (HTTP %d)" % r.status_code)
            if r.status_code == 429:
                wait = cc._retry_after(r) or 0
                if re.search(r"per day|\(TPD\)|\(RPD\)", r.text):
                    raise LargeModelUnavailable("Groq daily quota reached")
                if attempt == 0 and wait <= self.max_wait_s:
                    time.sleep(max(wait, 1))
                    continue
                raise LargeModelUnavailable("Groq rate limit (retry in %.0fs)" % wait)
            if r.status_code >= 500:
                last = "Groq HTTP %d" % r.status_code
                time.sleep(2)
                continue
            if r.status_code >= 400:
                raise LargeModelUnavailable("Groq HTTP %d: %s" % (r.status_code, r.text[:120].replace("\n", " ")))
            return r.json()
        raise LargeModelUnavailable(last)

    def answer(self, prompt):
        """-> (text, seconds, extras). The same prompt asked again while CARE is running gets the remembered answer
        (no Groq call, no tokens used, extras["large_cached"] = True)."""
        t0 = time.time()
        k = ("answer", cc.GROQ_MODEL, prompt)
        hit = self._memo_get(k)
        if hit is not None:
            return hit, time.time() - t0, {"large_prompt_tokens": 0, "large_completion_tokens": 0, "large_cached": True}
        j = self._post({"model": cc.GROQ_MODEL, "messages": [{"role": "user", "content": prompt}]})
        text = (j.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        if not text.strip():
            raise LargeModelUnavailable("empty answer from large model")
        self._memo_put(k, text)
        usage = j.get("usage") or {}
        return text, time.time() - t0, {"large_prompt_tokens": usage.get("prompt_tokens"),
                                        "large_completion_tokens": usage.get("completion_tokens"), "large_cached": False}

    def second_opinion_letter(self, prompt):
        """Independent answer from a second large model (warning check for escalated multiple choice).
        Remembered in memory like answer(), until CARE restarts."""
        k = ("second", prompt)
        hit = self._memo_get(k)
        if hit is not None:
            return hit
        last = "unknown"
        for model in (config.SECOND_MODEL, config.SECOND_MODEL_FALLBACK):
            try:
                j = self._post({"model": model, "messages": [{"role": "user", "content": prompt}],
                                "temperature": 0, "max_tokens": 1500})
            except LargeModelUnavailable as e:
                last = "%s: %s" % (model, e)
                continue
            txt = (j.get("choices") or [{}])[0].get("message", {}).get("content") or ""
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S)
            out = (cc.extract_letter(txt.strip()), model)
            self._memo_put(k, out)
            return out
        raise LargeModelUnavailable(last)
