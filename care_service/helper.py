"""Question suggestions for the chat page.

While the user types a short bare phrase ("capital of australia") or a misspelt question ("Who inventd the telefone?"),
the local model proposes one complete question. The chat page shows it as "Did you mean …"; the user can take it, edit
it or ignore it. Nothing is ever changed without the user choosing it, and the router, its risk check and its
thresholds are not involved: whatever the user finally sends is routed like any typed question.

A live check (research/12_helper) found rewording does not reduce escalations; the value is clarity and spelling.
Suggestions are remembered in memory until CARE restarts.
"""
import collections
import difflib
import os
import re
import threading

import requests

QUESTION_START = {
    "who", "what", "whats", "what's", "which", "where", "when", "why", "how", "whom", "whose",
    "is", "are", "was", "were", "do", "does", "did", "can", "could", "should", "would", "will", "has", "have", "had",
    "name", "list", "explain", "describe", "tell", "give", "define", "compare", "write", "find", "calculate", "solve",
    "in", "on", "at", "for", "if", "please", "summarize", "summarise", "translate",
}
MAX_WORDS = 12                    # only short messages; longer ones are left exactly as typed
_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*")
_DICT_PATHS = ("/usr/share/dict/words", "/usr/dict/words")
_EXTRA_WORDS = {  # common words missing from the macOS word list's base forms
    "university", "hyderabad", "india", "online", "email", "website", "internet", "software", "app", "covid",
}

_words = None
_words_lock = threading.Lock()


def _dictionary():
    global _words
    with _words_lock:
        if _words is None:
            w = set()
            for p in _DICT_PATHS:
                if os.path.exists(p):
                    try:
                        with open(p, encoding="utf-8", errors="ignore") as f:
                            w = {ln.strip().lower() for ln in f if ln.strip()}
                    except OSError:
                        w = set()
                    break
            _words = w | _EXTRA_WORDS if w else set()
        return _words


def _known(word, words):
    w = word.lower().strip("'-")
    if w in words:
        return True
    for suf, add in (("ies", "y"), ("es", ""), ("s", ""), ("ed", ""), ("ed", "e"), ("ing", ""), ("ing", "e"),
                     ("ers", ""), ("er", ""), ("er", "e"), ("est", ""), ("ly", ""), ("'s", ""), ("ment", ""), ("ments", ""),
                     ("ion", ""), ("ion", "e"), ("ation", "e"), ("ations", "e")):
        if w.endswith(suf) and len(w) - len(suf) >= 3 and (w[: -len(suf)] + add) in words:
            return True
    if len(w) > 4 and w[-1] == w[-2] and w[:-1] in words:     # doubled consonant before -ed/-ing already stripped
        return True
    return False


def unknown_words(message):
    """Words of 4+ letters that are not in the system word list (likely typos), lower-case or capitalised
    ("Australio"). All-capital and mixed-case words (USA, iPhone) are skipped. A real name missing from the list
    (Nvidia) is flagged too, but worth_showing() then offers nothing unless the model actually changes it.
    Empty when no word list is available."""
    words = _dictionary()
    if not words:
        return []
    out = []
    for t in _WORD.findall(message):
        if len(t) >= 4 and (t.islower() or (t[0].isupper() and t[1:].islower())) and not _known(t, words):
            out.append(t)
    return out


def suggestion_reason(message):
    """'bare' (short phrase without a question word), 'typo' (short question with likely misspellings) or None."""
    m = (message or "").strip()
    if not m or "\n" in m:
        return None
    toks = m.split()
    if len(toks) > MAX_WORDS or len(m) > 160:
        return None
    first = re.sub(r"[^a-z']", "", toks[0].lower())
    if "?" not in m and first not in QUESTION_START:
        return "bare"
    return "typo" if unknown_words(m) else None


def worth_showing(message, suggestion, reason):
    """A suggestion is shown only if it differs from the message and, for a full question, actually corrects a flagged
    word (the word list flags some correct words, e.g. lower-case names; then the model keeps them and nothing shows)."""
    if not suggestion or same_question(suggestion, message):
        return False
    if reason == "typo":
        new = set(_norm(suggestion).split())
        return any(_norm(w) not in new for w in unknown_words(message))
    return reason == "bare"


def needs_rewrite(message):
    """True if a suggestion may be worth asking the local model for."""
    return suggestion_reason(message) is not None


PROMPT = ("Rewrite the user's message as one clear, correctly spelled question. Keep the meaning and keep every name, "
          "fixing its spelling and writing out short forms. Do not add details that are not in the message. Do not answer it. "
          "Reply with the question only.\n\n"
          "Message: capital of france\nQuestion: What is the capital of France?\n\n"
          "Message: who inventd the telefone\nQuestion: Who invented the telephone?\n\n"
          "Message: who foundd microsfot\nQuestion: Who founded Microsoft?\n\n"
          "Message: oxford uni\nQuestion: What is the University of Oxford?\n\n"
          "Message: %s\nQuestion:")


def _norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def same_question(a, b):
    return _norm(a) == _norm(b)


def _keeps_meaning(original, rewritten):
    """Every content word of the original (3+ letters) must still be recognisable in the rewrite."""
    stop = {"the", "and", "for", "who", "what", "which", "where", "when", "why", "how", "are", "was", "were", "does",
            "did", "with", "from", "that", "this", "into", "about", "its", "his", "her", "their"}
    new = [w for w in _norm(rewritten).split()]
    for w in _norm(original).split():
        if len(w) < 3 or w in stop:
            continue
        if not any(difflib.SequenceMatcher(None, w, n).ratio() >= 0.6 or (len(w) >= 3 and n.startswith(w)) for n in new):
            return False
    return True


def clean_rewrite(original, raw):
    """First line of the model's reply, without labels or quotes; None if it is not a usable restatement."""
    if not raw:
        return None
    line = next((ln.strip() for ln in str(raw).splitlines() if ln.strip()), "")
    line = re.sub(r"^(question|rewritten question|q)\s*[:\-]\s*", "", line, flags=re.I).strip().strip('"“”\'` ')
    if not line or len(line) > 200 or len(line.split()) > 2 * MAX_WORDS + 4:
        return None
    if re.match(r"^(message|answer)\s*:", line, re.I):
        return None
    if not _keeps_meaning(original, line):
        return None                                   # the model dropped or changed a word: keep what the user typed
    if not line.endswith("?"):
        line = line.rstrip(".!") + "?"
    return line


class QuestionHelper(object):
    """Proposes a complete question for short or misspelt messages with the local model (temperature 0).
    Remembered in memory until CARE restarts."""

    def __init__(self, size=500, timeout_s=30):
        self.size, self.timeout_s = size, timeout_s
        self._memo, self._lock = collections.OrderedDict(), threading.Lock()

    def _call(self, message):
        from care_collect import common as cc
        r = requests.post(cc.OLLAMA_URL, json={"model": cc.OLLAMA_MODEL, "prompt": PROMPT % message, "stream": False,
                                               "options": {"temperature": 0.0, "num_predict": 48, "stop": ["\n\n", "Message:"]}},
                          timeout=self.timeout_s)
        r.raise_for_status()
        return r.json().get("response", "")

    def rewrite(self, message):
        """-> restated question, or None (keep the user's wording). Never raises."""
        k = _norm(message)
        with self._lock:
            if k in self._memo:
                self._memo.move_to_end(k)
                return self._memo[k]
        try:
            out = clean_rewrite(message, self._call(message))
        except Exception:
            return None                               # helper failures never block the question; do not remember them
        if out is not None and same_question(out, message):
            out = None
        with self._lock:
            self._memo[k] = out
            while len(self._memo) > self.size:
                self._memo.popitem(last=False)
        return out

    def suggest(self, message):
        """-> a complete question to offer the user, or None (nothing worth showing). Never raises."""
        reason = suggestion_reason(message)
        if reason is None:
            return None
        out = self.rewrite(message)
        return out if worth_showing(message, out, reason) else None
