"""
care_common.py -- shared helpers for CARE data collection (Phase A onward)
==========================================================================
Fixes over the Phase 1/2 scripts:
  * FIXED GRADER. The old multiple-choice grader upper-cased the whole response
    and took the first standalone A-D, so the article "a" was read as answer "A".
    The old functions are kept as old_extract_* so audit_labels.py can measure
    exactly how many labels the bug affected.
  * Fails LOUDLY on an invalid API key (401/403) instead of silently storing
    empty answers (this is what produced 990/990 empty answers earlier).
  * Records small-model log-prob features (if your Ollama supports them) and
    token counts for both models (needed for real dollar cost in Phase D).
  * Atomic CSV writes so Ctrl+C mid-save cannot corrupt the dataset.

Python 3.8 compatible.
"""

import os
import re
import time
import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = "phi3:mini"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-120b"


# ---------------------------------------------------------------------
# GRADING
# ---------------------------------------------------------------------

_NUM = r"(?<![\w.])-?\d+(?:\.\d+)?"

# gpt-oss-120b (and others) typeset maths with Unicode and LaTeX: U+2212 minus, U+2011
# non-breaking hyphen, U+202F/U+00A0/U+2009 as thousands separators ("6 935"), "1{,}598",
# "\$114,200".  v1 graded such CORRECT answers as wrong.
_MINUS_CHARS = "\u2212\u2011\u2010\u2012\u2013\u2014\ufe63\uff0d"
_THIN_SPACES = "\u202f\u00a0\u2009\u2007\u2008\u200a"


_SUBSUP_DIGITS = {ord(c): str(i) for i, c in enumerate("\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089")}
_SUBSUP_DIGITS.update({ord(c): str(i) for i, c in enumerate("\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079")})


def normalize_math_text(text):
    t = str(text)
    t = t.translate(_SUBSUP_DIGITS)                                       # H\u2082O -> H2O
    for ch in _MINUS_CHARS:
        t = t.replace(ch, "-")
    t = re.sub("(?<=\\d)[%s](?=\\d{3}(?!\\d))" % _THIN_SPACES, "", t)   # 6<thin>935 -> 6935
    for ch in _THIN_SPACES:
        t = t.replace(ch, " ")
    t = t.replace("{,}", "").replace("\\$", "$").replace("\\%", "%")
    t = re.sub(r"(?<=\d)\\[,;! ](?=\d)", "", t)                          # 6\,935 -> 6935
    return t.replace("\u00d7", "*").replace("\u00b7", "*")


def extract_number(text):
    """Final numeric answer. Priority: \\boxed{..}  >  explicit 'answer is 18'  >
    the single number in the last bold span of the tail  >  last number in the text."""
    if not text:
        return None
    t = normalize_math_text(text).replace(",", "")
    boxed = [m.end() for m in re.finditer(r"\\boxed\{", t)]
    if boxed:
        m = re.search(r"-?\d+(?:\.\d+)?", t[boxed[-1]:boxed[-1] + 80])
        if m:
            return m.group(0)
    marked = re.findall(r"(?i:answer)\s*(?:is|:|=)?\s*[:=]?\s*\$?\s*(-?\d+(?:\.\d+)?)", t)
    if marked:
        return marked[-1]
    for span in reversed(re.findall(r"\*\*([^*]{1,120})\*\*", t[-400:])):
        if re.match(r"\W*(step|question|part|problem|given|solution)\b", span, re.I):
            continue
        nums = re.findall(_NUM, span)
        if len(nums) == 1:
            return nums[0]
    nums = re.findall(_NUM, t)
    return nums[-1] if nums else None


_COPULA_NUM = re.compile(r"(?:\bis\b|\bare\b|\bequals\b|\bwill be\b|=|\u2248)\s*\$?\s*(-?\d+(?:\.\d+)?)")


def candidate_numbers(text):
    """Plausible FINAL numeric answers (v3).  The primary extraction (boxed / 'answer is' /
    last bold / last number) is always first.  When the answer has no explicit marker, the
    number in the LAST result statement ('... is 7', '... = 915') is also accepted: small
    models often state the right result and then ramble ('... deficit of 27 units',
    'So, 239 + end_of_text'), which made 'last number' mark correct answers wrong.
    'H hours M minutes' also yields the total in minutes."""
    if not text:
        return []
    t = normalize_math_text(text).replace(",", "")
    out = []
    primary = extract_number(text)
    if primary is not None:
        out.append(primary)
    explicit = ("\\boxed{" in t) or re.search(r"(?i:answer)\s*(?:is|:|=)?\s*[:=]?\s*\$?\s*-?\d", t)
    if not explicit:
        ms = _COPULA_NUM.findall(t)
        if ms and ms[-1] not in out:
            out.append(ms[-1])
    hm = re.search(r"(\d+)\s*hours?\s*(?:and\s*)?(\d+)\s*minutes?", t, re.I)
    if hm:
        out.append(str(int(hm.group(1)) * 60 + int(hm.group(2))))
    return out


def extract_letter(text):
    """Multiple-choice letter A-D, case-sensitive (so the article 'a' is never
    mistaken for option A). Returns None when the answer cannot be parsed."""
    if not text:
        return None
    t = text.strip()

    marked = re.findall(r"(?i:answer|option|choice)\s*(?:is|would be|should be|:|=|-)?\s*[:\-]?\s*\**\(?([ABCD])\b", t)
    if marked:
        return marked[-1]
    m = re.match(r"\W{0,3}\(?([ABCD])(?:\)|\.|:|,|\*|\s*\Z|\s*\n)", t)
    if m:
        return m.group(1)
    # verbose forms: "B is the correct option because...", "C is correct. A and B are wrong."
    m = re.match(r"\W{0,3}\(?([ABCD])\)?\s+(?:is|would be|seems|looks)\b", t)
    if m:
        return m.group(1)
    marked = re.findall(r"\b([ABCD])\)?\s+is\s+(?:the\s+)?(?:correct|right|best)\b", t)
    if marked:
        return marked[-1]
    # "D - Spain", "C Excluded, because ..." (B/C/D cannot be English articles); "A - ..." only with a dash/colon
    m = re.match(r"\W{0,3}\(?([BCD])\)?\s*(?:[-:]\s|\s(?=[A-Z0-9]))", t) or re.match(r"\W{0,3}\(?(A)\)?\s*[-:]\s", t)
    if m:
        return m.group(1)
    # restated question, then a single option line such as "\nB) heterosexual ..."
    firsts = set(re.findall(r"(?m)^\s*\(?\**([ABCD])[\)\.:]", t))
    if len(firsts) == 1:
        return firsts.pop()
    m = re.search(r"\*\*\(?([ABCD])\)?\*\*", t)
    if m:
        return m.group(1)
    if len(t) <= 30:  # very short reply: accept a single unambiguous letter
        found = set(re.findall(r"\b([ABCD])\b", t))
        if len(found) == 1:
            return found.pop()
    return None


def parse_answer(text, fmt):
    if fmt == "numeric":
        return extract_number(text)
    if fmt == "mc_letter":
        return extract_letter(text)
    return None


def score_answer(response_text, ground_truth, fmt):
    if not response_text:
        return False
    if fmt == "numeric":
        try:
            gt = float(ground_truth)
        except ValueError:
            return False
        for x in candidate_numbers(response_text):
            try:
                if abs(float(x) - gt) < 1e-6:
                    return True
            except ValueError:
                pass
        return False
    if fmt == "mc_letter":
        return extract_letter(response_text) == ground_truth
    return substring_match(response_text, ground_truth)


_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
         "eighteen", "nineteen"]
_TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}


def _number_words(n):
    if n < 20:
        return [_ONES[n]]
    t, o = divmod(n, 10)
    return [_TENS[t]] if o == 0 else ["%s-%s" % (_TENS[t], _ONES[o]), "%s %s" % (_TENS[t], _ONES[o])]


def substring_match(response_text, ground_truth):
    """Factual-question grader. v1 used a raw substring test, so '7' matched
    inside '17' and 'seven' never matched '7'. v2: word-boundary match, optional
    plural 's', and spelled-out numbers (0-99)."""
    resp = str(response_text).translate(_SUBSUP_DIGITS).lower()
    gt = str(ground_truth).translate(_SUBSUP_DIGITS).strip().lower()
    cands = [gt]
    if gt.isdigit() and int(gt) < 100:
        cands += _number_words(int(gt))
    for c in cands:
        if c.isdigit():
            pat = r"(?<![\d.,])" + re.escape(c) + r"(?!\d|[.,]\d)"
        else:
            pat = r"\b" + re.escape(c) + r"s?\b"
        if re.search(pat, resp):
            return True
    return False


# --- the ORIGINAL (buggy) graders, kept only so the audit can quantify the bug ---

def old_extract_number(text):
    text = text.replace(",", "")
    matches = re.findall(r"-?\d+\.?\d*", text)
    return matches[-1] if matches else None


def old_extract_letter(text):
    m = re.search(r"\b([ABCD])\b", text.upper())
    return m.group(1) if m else None


def old_score_answer(response_text, ground_truth, fmt):
    if not response_text:
        return False
    if fmt == "numeric":
        x = old_extract_number(response_text)
        if x is None:
            return False
        try:
            return abs(float(x) - float(ground_truth)) < 1e-6
        except ValueError:
            return False
    if fmt == "mc_letter":
        return old_extract_letter(response_text) == ground_truth
    return str(ground_truth).lower() in response_text.lower()


# ---------------------------------------------------------------------
# MODEL CALLS
# ---------------------------------------------------------------------

_LOGPROBS_OK = None


def logprobs_supported():
    """Probe once whether this Ollama build returns token log-probs."""
    global _LOGPROBS_OK
    if _LOGPROBS_OK is None:
        try:
            r = requests.post(OLLAMA_URL, json={
                "model": OLLAMA_MODEL, "prompt": "Say hi.", "stream": False,
                "logprobs": True, "options": {"num_predict": 3}}, timeout=180)
            r.raise_for_status()
            _LOGPROBS_OK = bool(r.json().get("logprobs"))
        except Exception:
            _LOGPROBS_OK = False
    return _LOGPROBS_OK


def _logprob_features(lp_list):
    vals = [t["logprob"] for t in lp_list if isinstance(t, dict) and t.get("logprob") is not None]
    if not vals:
        return {}
    first = vals[:5]
    out = {"lp_mean": sum(vals) / len(vals), "lp_min": min(vals),
           "lp_first5_mean": sum(first) / len(first), "lp_ntokens": len(vals)}
    out.update(_topk_features(lp_list))
    return out


def _topk_features(lp_list):
    """Answer-level uncertainty from the top-k alternatives at each position (needs
    top_logprobs). first_*: the very first generated token (for multiple choice this is
    usually the answer letter).  mean_*: averaged over all positions."""
    import math
    margins, ents = [], []
    first = {}
    for i, t in enumerate(lp_list):
        top = t.get("top_logprobs") if isinstance(t, dict) else None
        lps = sorted([x["logprob"] for x in (top or []) if isinstance(x, dict) and x.get("logprob") is not None], reverse=True)
        if len(lps) < 2:
            continue
        ps = [math.exp(v) for v in lps]
        z = sum(ps)
        ent = -sum((p / z) * math.log(p / z) for p in ps if p > 0)
        margin = lps[0] - lps[1]
        margins.append(margin)
        ents.append(ent)
        if i == 0:
            first = {"first_margin": margin, "first_entropy": ent, "first_top1_prob": ps[0]}
    if not margins:
        return {}
    out = dict(first)
    out["mean_margin"] = sum(margins) / len(margins)
    out["min_margin"] = min(margins)
    out["mean_entropy"] = sum(ents) / len(ents)
    out["max_entropy"] = max(ents)
    return out


# The small model is decoded GREEDILY (temperature 0, fixed seed): a deployed router must
# not depend on a sampling coin-flip, and labels must be reproducible. (With Ollama's default
# temperature the SAME query was graded differently on a second run 29% of the time.)
SMALL_OPTIONS = {"temperature": 0, "seed": 42, "num_predict": 768}   # cap: greedy decoding can loop forever


def call_small_model(prompt, retries=3, options=None):
    """Returns (text, latency_seconds, extras). extras may hold log-prob features
    and token counts. options=None -> greedy; options={} -> Ollama defaults.
    On total failure returns ("", None, {})."""
    opts = SMALL_OPTIONS if options is None else options
    payload = {"model": OLLAMA_MODEL, "prompt": prompt, "stream": False}
    if opts:
        payload["options"] = dict(opts)
    if logprobs_supported():
        payload["logprobs"] = True
        payload["top_logprobs"] = 5      # ignored by builds that do not support it
    last_err = "unknown"
    for attempt in range(retries):
        try:
            t0 = time.time()
            resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
            latency = time.time() - t0
            if resp.status_code >= 400 and "repeat limit" in resp.text:
                # Ollama aborted a looping generation: a real failure of the small model, not an outage
                return "", latency, {"small_loop": 1, "small_error": "token repeat limit (looping answer)"}
            resp.raise_for_status()
            j = resp.json()
            if not str(j.get("response", "")).strip():
                last_err = "empty response (done_reason=%s, eval_count=%s)" % (j.get("done_reason"), j.get("eval_count"))
                print("    (Ollama returned %s -> retrying)" % last_err)
                time.sleep(2 * (attempt + 1))
                continue
            extras = _logprob_features(j.get("logprobs") or [])
            extras["small_prompt_tokens"] = j.get("prompt_eval_count")
            extras["small_completion_tokens"] = j.get("eval_count")
            extras["small_decoding"] = "greedy" if opts.get("temperature") == 0 else "sampled"
            return j["response"], latency, extras
        except Exception as e:
            last_err = "%s: %s" % (type(e).__name__, str(e)[:120])
            print("    (Ollama attempt %d/%d failed: %s)" % (attempt + 1, retries, last_err[:100]))
            if attempt == retries - 1:
                return "", None, {"small_error": last_err}
            time.sleep(2 * (attempt + 1))
    return "", None, {"small_error": last_err}


class InvalidApiKey(RuntimeError):
    pass


class DailyQuotaExceeded(RuntimeError):
    """Groq's per-DAY token/request quota is used up. Waiting seconds will not help."""
    def __init__(self, message, wait_seconds=None):
        RuntimeError.__init__(self, message)
        self.wait_seconds = wait_seconds


def parse_duration_seconds(text):
    """'try again in 1h2m3.5s' / '6m30s' / '45.2s' -> seconds (None if absent)."""
    m = re.search(r"try again in\s*((?:\d+(?:\.\d+)?h)?\s*(?:\d+(?:\.\d+)?m(?!s))?\s*(?:\d+(?:\.\d+)?s)?)", text or "")
    if not m or not m.group(1).strip():
        return None
    g = m.group(1)
    total = 0.0
    for val, unit in re.findall(r"(\d+(?:\.\d+)?)([hms])", g):
        total += float(val) * {"h": 3600, "m": 60, "s": 1}[unit]
    return total or None


def _retry_after(resp):
    ra = resp.headers.get("retry-after")
    if ra:
        try:
            return float(ra)
        except ValueError:
            pass
    return parse_duration_seconds(resp.text)


def call_large_model(prompt, retries=4):
    """Returns (text, latency_seconds, extras). Raises InvalidApiKey on 401/403
    so a bad key stops the run instead of silently storing empty answers."""
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise InvalidApiKey("GROQ_API_KEY is not set in this shell.")
    last_err = "unknown"
    for attempt in range(retries):
        try:
            t0 = time.time()
            resp = requests.post(
                GROQ_URL,
                headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
                json={"model": GROQ_MODEL, "messages": [{"role": "user", "content": prompt}]},
                timeout=(10, 40))          # (connect, read): earlier 90 s hangs cost minutes per row
            latency = time.time() - t0
            if resp.status_code in (401, 403):
                raise InvalidApiKey("Groq rejected the API key (HTTP %d): %s" % (resp.status_code, resp.text[:200]))
            if resp.status_code == 429:
                ra = _retry_after(resp)
                if re.search(r"per day|\(TPD\)|\(RPD\)", resp.text):
                    raise DailyQuotaExceeded("Groq DAILY quota reached: " + resp.text[:260].replace("\n", " "), ra)
                wait = min(max(ra or 0, 5 * (attempt + 1)) + 1, 75)
                print("    (per-minute rate limit, waiting %ds as Groq requested...)" % wait)
                time.sleep(wait)
                continue
            if resp.status_code >= 500:                      # Groq over capacity / transient: back off, keep the reason
                last_err = "HTTP %d: %s" % (resp.status_code, resp.text[:160].replace("\n", " "))
                print("    (Groq %s -> retrying in %ds)" % (last_err[:90], 15 * (attempt + 1)))
                time.sleep(15 * (attempt + 1))
                continue
            if resp.status_code >= 400:
                last_err = "HTTP %d: %s" % (resp.status_code, resp.text[:160].replace("\n", " "))
                print("    (Groq %s)" % last_err[:110])
                break
            j = resp.json()
            usage = j.get("usage") or {}
            extras = {"large_prompt_tokens": usage.get("prompt_tokens"),
                      "large_completion_tokens": usage.get("completion_tokens")}
            msg = j["choices"][0]["message"]
            text = msg.get("content") or ""
            if not text.strip():
                last_err = "empty content (finish_reason=%s, completion_tokens=%s)" % (
                    j["choices"][0].get("finish_reason"), usage.get("completion_tokens"))
                print("    (Groq returned %s)" % last_err)
                time.sleep(2)
                continue
            return text, latency, extras
        except (InvalidApiKey, DailyQuotaExceeded):
            raise
        except Exception as e:
            last_err = "%s: %s" % (type(e).__name__, str(e)[:120])
            print("    (Groq attempt %d/%d failed: %s)" % (attempt + 1, retries, last_err[:100]))
            if attempt == retries - 1:
                print("    (Groq call failed: %s)" % last_err)
                return "", None, {"large_error": last_err}
            time.sleep(3 * (attempt + 1))
    return "", None, {"large_error": last_err}


# ---------------------------------------------------------------------
# ROW COLLECTION + IO
# ---------------------------------------------------------------------

def collect_row(query, tier, fmt, ground_truth, source_query=None):
    small_ans, small_lat, s_ex = call_small_model(query)
    small_ok = score_answer(small_ans, ground_truth, fmt)
    large_ans, large_lat, l_ex = call_large_model(query)
    large_ok = score_answer(large_ans, ground_truth, fmt)
    row = {
        "query": query, "tier": tier, "format": fmt, "ground_truth": ground_truth,
        "small_answer": small_ans, "small_correct": small_ok, "small_latency": small_lat,
        "large_answer": large_ans, "large_correct": large_ok, "large_latency": large_lat,
        "label_needs_large": 1 if (not small_ok and large_ok) else 0,
        "source_query": source_query,
    }
    row.update(s_ex)
    row.update(l_ex)
    return row


def save_csv_atomic(df, path):
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


class FailureGuard(object):
    """Stops the run if the large model keeps returning empty answers."""

    def __init__(self, limit=5):
        self.limit, self.count = limit, 0

    def check(self, row):
        if not row["large_answer"]:
            self.count += 1
        else:
            self.count = 0
        if self.count >= self.limit:
            raise RuntimeError("%d consecutive empty large-model answers -- stopping. "
                               "Check GROQ_API_KEY / rate limits, then re-run (progress is saved)." % self.limit)


# ---------------------------------------------------------------------
# DATASET + SPLIT LOADING (used by train_classifier / compute_* scripts)
# ---------------------------------------------------------------------

from care_collect.paths import data_path  # noqa: E402

SPLITS_CSV = data_path("splits.csv")
REGRADED_CSV = data_path("care_full_results_regraded.csv")


def default_csv(legacy="care_full_results.csv"):
    """After audit_labels.py + make_splits.py have run, analysis scripts read the
    RE-GRADED data (fixed labels). Before that, they behave exactly as before."""
    if os.path.exists(SPLITS_CSV) and os.path.exists(REGRADED_CSV):
        print("[care_common] using re-graded labels + leakage-safe splits")
        return REGRADED_CSV
    print("[care_common] splits.csv not found -> legacy CSV and row-level random split")
    return data_path(legacy)


def split_frames(df, random_state=42):
    """Return (train, val, test). Uses the GROUP-aware splits.csv when present
    (paraphrases stay with their source query); otherwise reproduces the old
    row-level stratified 70/15/15 split exactly."""
    import pandas as pd
    if os.path.exists(SPLITS_CSV):
        sp = pd.read_csv(SPLITS_CSV)[["query", "split"]].drop_duplicates("query")
        base = df.drop(columns=["split"]) if "split" in df.columns else df
        m = base.drop_duplicates("query").merge(sp, on="query", how="inner")
        out = tuple(m[m["split"] == s].copy() for s in ("train", "val", "test"))
        print("[care_common] split sizes -> train %d / val %d / test %d" % tuple(len(x) for x in out))
        return out
    from sklearn.model_selection import train_test_split
    tr, temp = train_test_split(df, test_size=0.30, random_state=random_state, stratify=df["label_needs_large"])
    va, te = train_test_split(temp, test_size=0.50, random_state=random_state, stratify=temp["label_needs_large"])
    return tr, va, te
