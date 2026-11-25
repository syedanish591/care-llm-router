"""Feature construction shared by training (care_router.train) and serving (care_router.router).
Every formula here mirrors the collection scripts that produced the calibration data."""
import math
import re
from collections import Counter

import numpy as np

LET = "ABCD"
CONF = ["lp_mean", "lp_min", "lp_first5_mean", "lp_ntokens", "first_margin", "first_entropy", "first_top1_prob",
        "mean_margin", "min_margin", "mean_entropy", "max_entropy", "small_completion_tokens", "ans_len"]
SC = ["sc_agree", "sc_nuniq", "sc_match_greedy", "sc_unparsed"]
PERM = ["perm_agree", "perm_nuniq", "perm_match_orig", "perm_unparsed"]
KN = ["knn_wrong", "knn_wrong_w", "knn_sim_mean", "knn_sim_top"]
OS1 = ["os0_top", "os0_margin", "os0_entropy", "os0_mass", "os0_orig_prob"]
OS2 = OS1 + ["os_top", "os_margin", "os_entropy", "os_mass_mean", "os_top_std", "os_orig_prob", "os_argmax_is_orig", "os_argmax_agree"]
STAGE1 = {"mc": CONF + KN + OS1, "nonmc": CONF + KN}
STAGE2 = {"mc": CONF + PERM + KN + OS2, "nonmc": CONF + SC + KN}
# Text answers (amendment A7): kept separate from STAGE1/STAGE2 so that the certified MC/numeric artifacts are untouched.
TXT1 = ["txt_new_tokens", "txt_q_overlap"]
TXT2 = ["txt_jacc_mean", "txt_jacc_min", "txt_cover_mean"]
SHORT2 = ["sh_match", "sh_top", "sh_nuniq", "sh_in_verbose"]                     # A9: short-answer agreement (stage 2)
_WH = ["who", "what", "which", "where", "when", "how", "why", "in which", "name"]
TQ1 = ["q_words", "q_caps", "q_digit", "q_len_chars"] + ["q_wh%d" % i for i in range(len(_WH))]   # A10: question-only
TA1 = ["a_hedge", "a_len_words", "a_caps", "a_digits"]                                          # A10: from the greedy answer
TENT = ["ent_n", "ent_cover_samples", "ent_in_short"]                                           # A10: entity agreement
STAGE1_TEXT = {"base": CONF + KN, "txt": CONF + KN + TXT1, "short": CONF + KN, "final": CONF + KN + TQ1}
STAGE2_TEXT = {"base": CONF + SC + KN, "txt": CONF + SC + KN + TXT1 + TXT2, "short": CONF + SC + KN + SHORT2,
               "final": CONF + SC + KN + SHORT2 + TQ1 + TA1 + TENT}

MC_PAT = re.compile(r"^(.*?)\nA\) (.*)\nB\) (.*)\nC\) (.*)\nD\) (.*)\n(Answer with only the letter.*)$", re.S)
MC_TAIL = "Answer with only the letter (A, B, C, or D)."


def build_prompt(question, options=None):
    """Build the prompt in the exact template used for calibration. options: list of 4 strings or None."""
    question = str(question).strip()
    if options is None:
        return question
    if len(options) != 4:
        raise ValueError("CARE was calibrated on 4-option multiple choice; got %d options" % len(options))
    body = "\n".join("%s) %s" % (LET[i], str(o).strip()) for i, o in enumerate(options))
    return "%s\n%s\n%s" % (question, body, MC_TAIL)


def normalize_prompt(prompt):
    """Line endings / trailing spaces only; the calibration templates are otherwise used verbatim."""
    t = str(prompt).replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in t.strip().split("\n"))


_OPTION_LINE = re.compile(r"(?m)^\s*\(?[A-Ea-e][\).:]\s+\S")


def format_of(prompt):
    """'mc' (4-option calibration template), 'nonmc' (plain question) or 'unsupported' (looks like multiple choice
    but not in the calibrated template, e.g. 3 or 5 options) -- the guarantee does not cover 'unsupported'."""
    if MC_PAT.match(prompt):
        return "mc"
    if len(_OPTION_LINE.findall(prompt)) >= 2:
        return "unsupported"
    return "nonmc"


_NUMWORD = re.compile(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|"
                      r"sixty|seventy|eighty|ninety|hundred|thousand|million|half|third|quarter|dozen|twice|double|triple)\b", re.I)
_QTY = re.compile(r"\bhow (many|much|long|far|old)\b|\bwhat (is|was) the (total|sum|difference|product|number|cost|price)\b", re.I)


def display_text(text):
    """Text used to extract the answer SHOWN to the user. Small models sometimes answer, then invent and start a new
    question after a run of blank lines; cut there. Features and calibration keys still use the full raw text."""
    t = str(text or "")
    head = re.split(r"\n[ \t]*\n[ \t]*\n", t.strip(), maxsplit=1)[0]
    return head if head.strip() else t


def answer_type_of(question):
    """Grading/parsing type for a non-multiple-choice question, decided from the QUESTION (never from the answer):
    'numeric' if it contains a digit, or number words together with a quantity cue; otherwise 'substring' (text).
    On the calibration data this matches the dataset label for 1,682 of 1,682 non-MC questions."""
    q = str(question)
    if re.search(r"\d", q) or (_NUMWORD.search(q) and _QTY.search(q)):
        return "numeric"
    return "substring"


# ---------------- self-consistency (care_selfcons.run_row) ----------------
def sc_features(sample_keys, greedy_key):
    k = len(sample_keys)
    valid = [x for x in sample_keys if x is not None]
    top = Counter(valid).most_common(1)[0][1] if valid else 0
    return {"sc_agree": top / float(k), "sc_nuniq": len(set(valid)) + (len(sample_keys) - len(valid) > 0),
            "sc_match_greedy": (sum(x == greedy_key for x in sample_keys) / float(k)) if greedy_key is not None else 0.0,
            "sc_unparsed": (len(sample_keys) - len(valid)) / float(k)}


# ---------------- option permutation (care_perm.run_row) ----------------
def perm_features(picks):
    """picks: option TEXT chosen under [original, shift1, shift2, shift3] (None = unparsed)."""
    valid = [x for x in picks if x is not None]
    top = Counter(valid).most_common(1)[0][1] if valid else 0
    return {"perm_agree": top / 4.0, "perm_nuniq": len(set(valid)) + (len(picks) - len(valid) > 0),
            "perm_match_orig": (sum(x == picks[0] for x in picks[1:]) / 3.0) if picks[0] is not None else 0.0,
            "perm_unparsed": (4 - len(valid)) / 4.0}


# ---------------- option scoring (os_feats.build, one row) ----------------
def _ent(p):
    p = np.clip(p, 1e-12, 1)
    return float(-(p * np.log(p)).sum())


def os_features(P, orig_idx):
    """P: array (n_orders, 4) = probability of ORIGINAL option A..D under each order (order 0 = original).
    With n_orders == 1 only the stage-1 (os0_*) features are meaningful."""
    P = np.asarray(P, dtype=float)
    mass = P.sum(1)
    Pn = P / np.clip(mass[:, None], 1e-9, None)
    p0 = Pn[0]
    s0 = np.sort(p0)[::-1]
    f = {"os0_top": float(s0[0]), "os0_margin": float(s0[0] - s0[1]), "os0_entropy": _ent(p0), "os0_mass": float(mass[0]),
         "os0_orig_prob": float(p0[orig_idx]) if orig_idx >= 0 else 0.0}
    if P.shape[0] > 1:
        avg = Pn.mean(0)
        srt = np.sort(avg)[::-1]
        am = int(avg.argmax())
        f.update({"os_top": float(srt[0]), "os_margin": float(srt[0] - srt[1]), "os_entropy": _ent(avg),
                  "os_mass_mean": float(mass.mean()), "os_top_std": float(Pn[:, am].std()),
                  "os_orig_prob": float(avg[orig_idx]) if orig_idx >= 0 else 0.0,
                  "os_argmax_is_orig": int(am == orig_idx), "os_argmax_agree": float((Pn.argmax(1) == am).mean()),
                  "os_argmax_letter": LET[am]})
    return f


def orig_index(small_answer):
    """Index of the option the greedy answer chose (os_feats.build.orig_idx)."""
    s = str(small_answer).strip().upper()
    m = re.search(r"\b([ABCD])\b", s) or re.match(r"([ABCD])", s)
    return LET.index(m.group(1)) if m else -1


# ---------------- similar-question history ----------------
def embed(knn, texts):
    from sklearn.preprocessing import normalize
    return normalize(knn["svd"].transform(knn["tfidf"].transform(list(texts))))


def knn_features(Eq, Etr, wtr, gtr=None, gq=None, k=15):
    S = Eq @ Etr.T
    if gq is not None:
        S[np.asarray(gq)[:, None] == np.asarray(gtr)[None, :]] = -9
    idx = np.argsort(-S, axis=1)[:, :k]
    sims = np.take_along_axis(S, idx, 1)
    ws = np.clip(sims, 0, None) + 1e-6
    return np.c_[wtr[idx].mean(1), (wtr[idx] * ws).sum(1) / ws.sum(1), sims.mean(1), sims[:, 0]]


def composite(s1, s2, a, b):
    """Two-stage score: fast-keep lane (-1+s1), uncertain band (s2), fast-escalate lane (2+s1)."""
    a = -math.inf if a is None else a
    b = math.inf if b is None else b
    if s1 <= a:
        return -1 + s1
    if s1 >= b:
        return 2 + s1
    return s2


# ---------------- free-text input -> calibrated prompt (for the chat UI) ----------------
_OPT_LINE = re.compile(r"^\s*[\(\[]?([A-Da-d]|[1-4])[\)\]\.:]\s+(.+?)\s*$")
_OPT_ANY_LINE = re.compile(r"^\s*[\(\[]?([A-Ha-h]|[1-8])[\)\]\.:]\s+\S")
_INLINE = re.compile(r"(?:(?<=\s)|^)[\(\[]?([A-H])[\)\]\.:]\s+")
_TAIL = re.compile(r"\n?\s*(answer with only the letter.*|choose (the )?(correct|best) (answer|option).*)$", re.I | re.S)
_OPTIONS_LABEL = re.compile(r"\s*(options|choices)\s*:?\s*$", re.I)


def _norm_label(lbl):
    return {"1": "A", "2": "B", "3": "C", "4": "D"}.get(lbl, lbl.upper())


def parse_free_text(text):
    """Turn what a user types into (prompt, kind, question, options).
    kind: 'mc' (4 options found -> calibrated MC template), 'unsupported_mc' (options found but not exactly 4),
    'numeric' or 'text' (plain question; decided from the question wording)."""
    t = normalize_prompt(text)
    if MC_PAT.match(t):
        m = MC_PAT.match(t)
        opts = [m.group(i) for i in (2, 3, 4, 5)]
        return t, "mc", m.group(1), opts
    body = _TAIL.sub("", t).strip()
    lines = body.split("\n")
    # options on their own lines (A) / A. / (a) / 1) ...)
    opt_idx = [i for i, ln in enumerate(lines) if _OPT_ANY_LINE.match(ln)]
    if len(opt_idx) >= 2 and opt_idx == list(range(opt_idx[0], opt_idx[0] + len(opt_idx))) and opt_idx[-1] == len(lines) - 1:
        q = "\n".join(lines[:opt_idx[0]]).strip()
        q = _OPTIONS_LABEL.sub("", q).strip()
        found = [_OPT_LINE.match(lines[i]) for i in opt_idx]
        if len(opt_idx) == 4 and all(found) and [_norm_label(f.group(1)) for f in found] == list("ABCD") and q:
            opts = [f.group(2) for f in found]
            return build_prompt(q, opts), "mc", q, opts
        return body, "unsupported_mc", q, None
    # options inline: "Which planet ... A) Venus B) Mars C) Jupiter D) Saturn"
    marks = list(_INLINE.finditer(body))
    labels = [m_.group(1) for m_ in marks]
    if len(marks) >= 2 and labels == [chr(65 + i) for i in range(len(labels))]:
        q = _OPTIONS_LABEL.sub("", body[:marks[0].start()]).strip()
        parts = [body[marks[i].end():(marks[i + 1].start() if i + 1 < len(marks) else len(body))].strip(" ,;") for i in range(len(marks))]
        if len(marks) == 4 and q and all(parts):
            return build_prompt(q, parts), "mc", q, parts
        if q and all(parts):
            return q + "\n" + "\n".join("%s) %s" % (LET[i] if i < 4 else chr(65 + i), p) for i, p in enumerate(parts)), "unsupported_mc", q, None
    kind = "numeric" if answer_type_of(body) == "numeric" else "text"
    return body, kind, body, None


# ---------------- text answers (amendment A7, research/9_text/TEXT_PROTOCOL.md section 9) ----------------
_STOP = set("a an the of in on at to for from by with and or but is are was were be been being it its this that these those "
            "as which who whom whose what when where why how i you he she they we his her their our your my me him them "
            "there here not no yes so than then also known called named one".split())


def _norm_words(s):
    s = re.sub(r"[^0-9a-z ]+", " ", str(s).lower())
    return s.split()


def _first_sentence(text):
    t = display_text(text).strip()
    return re.split(r"(?<=[.!?])\s", t, maxsplit=1)[0] if t else ""


def _content(words):
    return set(w for w in words if w not in _STOP)


def text_stage1_features(question, greedy_text):
    """No extra model call: how much the answer's first sentence adds beyond the question."""
    fs = _content(_norm_words(_first_sentence(greedy_text)))
    q = _content(_norm_words(question))
    new = fs - q
    return {"txt_new_tokens": float(len(new)), "txt_q_overlap": float(len(fs & q) / len(fs)) if fs else 1.0}


_HEDGE = re.compile(r"(not sure|no (specific )?information|cannot|can't|unclear|fictional|there is no|may refer|could be|depends|as an ai|"
                    r"not aware|no record|unable|hypothetical|commonly|often associated|various)", re.I)
_CAPS = re.compile(r"\b([A-Z][\w'\u2019\-]+(?:\s+(?:of|de|the|and|von|van|la|le)?\s*[A-Z][\w'\u2019\-]+)*)")


def text_question_answer_features(question, greedy_text):
    """A10, no extra model call: question-only features (TQ1) and features of the greedy answer (TA1)."""
    q = str(question); a = str(greedy_text or "")
    out = {"q_words": float(len(q.split())), "q_caps": float(len(re.findall(r"\b[A-Z][a-z]+", q))),
           "q_digit": float(bool(re.search(r"\d", q))), "q_len_chars": float(len(q))}
    for i, w in enumerate(_WH):
        out["q_wh%d" % i] = float(bool(re.search(r"\b%s\b" % w, q.lower())))
    out.update({"a_hedge": float(len(_HEDGE.findall(a))), "a_len_words": float(len(a.split())),
                "a_caps": float(len(re.findall(r"\b[A-Z][a-z]+", a))), "a_digits": float(len(re.findall(r"\d+", a)))})
    return out


def _entities(text, question):
    first = re.split(r"(?<=[.!?])\s", (text or "").strip())[0]
    qn = set(text_normalize(question).split())
    found = _CAPS.findall(first)[1:] if first[:1].isupper() else _CAPS.findall(first)
    out = set()
    for m in found:
        n = text_normalize(m)
        if n and not set(n.split()) <= qn:
            out.add(n)
    return out


def text_entity_features(question, greedy_text, samples, short_greedy, short_samples):
    """A10: do the named entities of the greedy answer's first sentence reappear in the samples and in the short answers?"""
    E = _entities(greedy_text, question)
    if not E:
        return {"ent_n": 0.0, "ent_cover_samples": 0.0, "ent_in_short": 0.0}
    sam = [" %s " % text_normalize(x) for x in (samples if isinstance(samples, list) else [])]
    cov = float(np.mean([any((" %s " % e) in x for e in E) for x in sam])) if sam else 0.0
    shs = [" %s " % text_normalize(x) for x in (short_samples if isinstance(short_samples, list) else [])] + [" %s " % text_normalize(short_greedy or "")]
    return {"ent_n": float(len(E)), "ent_cover_samples": cov, "ent_in_short": float(np.mean([any((" %s " % e) in x for e in E) for x in shs]))}


def text_agree_features(greedy_text, sample_texts):
    """Word-overlap agreement between the greedy answer and the samples (first-sentence content words)."""
    g = _content(_norm_words(_first_sentence(greedy_text)))
    jac, cov = [], []
    for s in sample_texts:
        f = _content(_norm_words(_first_sentence(s)))
        allw = set(_norm_words(s))
        u = g | f
        jac.append(len(g & f) / len(u) if u else 0.0)
        cov.append(len(g & allw) / len(g) if g else 0.0)
    if not jac:
        return {"txt_jacc_mean": 0.0, "txt_jacc_min": 0.0, "txt_cover_mean": 0.0}
    return {"txt_jacc_mean": float(np.mean(jac)), "txt_jacc_min": float(np.min(jac)), "txt_cover_mean": float(np.mean(cov))}


def short_agree_features(short_greedy, short_samples, verbose_answer):
    """A9. Agreement among short answers ("name or a few words" prompt) and with the full answer that is served.
    sh_match: share of samples equal to the short greedy answer (normalised); sh_top: share of the most common short
    answer; sh_nuniq: number of distinct short answers; sh_in_verbose: 1 if the short greedy answer occurs in the full answer."""
    g = text_normalize(short_greedy or "")
    s = [text_normalize(x or "") for x in (short_samples or [])]
    if not g or not s:
        return {"sh_match": 0.0, "sh_top": 0.0, "sh_nuniq": float(len(set(s + [g]))), "sh_in_verbose": 0.0}
    c = Counter(s + [g])
    inv = (" %s " % g) in (" %s " % text_normalize(verbose_answer or ""))
    return {"sh_match": float(np.mean([x == g for x in s])), "sh_top": float(c.most_common(1)[0][1] / (len(s) + 1)),
            "sh_nuniq": float(len(c)), "sh_in_verbose": float(inv)}


_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~" + "\u2018\u2019\u00b4`\u201c\u201d\u2013\u2014")


def text_normalize(s):
    """TriviaQA answer normalisation (A7 grader and text B3 rule): lower case, no punctuation, no articles, single spaces."""
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())
