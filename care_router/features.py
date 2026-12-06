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


# ---------------- serving population filter (audit 2026-12) ----------------
# The certificates cover P_numeric = GSM8K/arithmetic word problems and calculations, and P_text = short TriviaQA-style
# factual questions. answer_type_of() (frozen: it defines population membership) calls ANY question with a digit
# numeric, so "Which 1960s band sang Yellow Submarine?" would be answered as a calculation ("1960") under the numeric
# certificate, and nothing stopped "Explain gradient descent" from being served under the short-fact text certificate.
# These two checks only ESCALATE such questions; they were designed on development and unused pool questions and verified
# to keep every fresh calibration/test question in its population (research/11_audit/population_rules.py).
_ARITH = re.compile(r"\d\s*[-+*/×÷^]\s*\(?-?\.?\d|\d\s*(plus|minus|times|divided by|multiplied by|over)\s*-?\d", re.I)
_QTY_WIDE = re.compile(
    r"\bhow (many|much|long|far|old|fast|tall|high|heavy|big|large|wide|deep|often|soon)\b|"
    r"\bwhat(?:'s|\s+is|\s+was|\s+are|\s+were|\s+will be|\s+would be)\s+(the\s+|her\s+|his\s+|their\s+|its\s+|our\s+|my\s+)?"
    r"(total|sum|difference|product|quotient|number|cost|price|value|average|mean|percent|percentage|ratio|area|"
    r"perimeter|volume|speed|distance|amount|remainder|result|profit|loss|change|balance|time|age|weight|length|"
    r"height|width|rate|fraction|probability|score|salary|income|revenue|savings|discount|tax|interest|square|cube|"
    r"half|double|twice|answer|combined|final|minimum|maximum|least|greatest)\b|"
    r"\b(calculate|compute|solve|evaluate|simplify|estimate|round|convert)\b|\bfind (out )?the\b|%|\bpercent\b|\$\s*\d", re.I)
_MATH_CUE = re.compile(
    r"\b(combined|total|average|sum|twice|thrice|times as|half|altogether|in all|remaining|left|each|per|more than|"
    r"less than|fewer|older|younger|faster|slower|longer|shorter|costs?|price|pays?|paid|earns?|spends?|saves?|buys?|"
    r"sells?|speed|distance|minutes|hours|days|weeks|months|miles|pounds|dollars|cents|meters|feet|inches|"
    r"kilograms|grams|liters|gallons)\b|\$", re.I)
_NUM_TOKEN = re.compile(r"\d+(?:[.,]\d+)?")
_FACT_START = re.compile(r"^\W*(who|whom|whose|which|where|when|name|in which|in what year|on which|at which)\b", re.I)


def looks_quantitative(question):
    """True for calculations and word problems (the certified numeric population): an arithmetic expression, a
    quantity question or calculation verb, two or more numbers, or numbers (digits or number words) together with
    a word-problem cue."""
    q = str(question)
    if _FACT_START.match(q) and len(re.findall(r"[.?!](\s|$)", q.strip())) <= 1 and not (_ARITH.search(q) or _QTY_WIDE.search(q)):
        return False                                  # "Who had a 70s No 1 hit ...?": a factual question about a number
    n_digits = len(_NUM_TOKEN.findall(q))
    n_all = n_digits + len(_NUMWORD.findall(q))
    return bool(_ARITH.search(q) or _QTY_WIDE.search(q) or n_digits >= 2 or (n_all >= 2 and _MATH_CUE.search(q))
                or (_NUMWORD.search(q) and _QTY.search(q)))


_LONG_FORM = re.compile(
    r"^\W*(please\s+)?(explain|describe|discuss|compare|contrast|differentiate|distinguish|elaborate|derive|prove|"
    r"summari[sz]e|outline|write|draft|compose|list|illustrate|analy[sz]e|critique|argue|justify|teach)\b|"
    r"^\W*(please\s+)?(walk me through|tell me (about|how|why)|give me\b|help me\b|can you (explain|describe|write|help|tell)|"
    r"what do you think|what are your thoughts|what would you recommend|what should i\b|how (do|can|should|would) (i|we|you)\b|"
    r"why (do|does|did|is|are|was|were|should|would|can)\b)", re.I)


def looks_long_form(question):
    """True for explanations, advice, writing and other long-form requests (no automatic grader; outside P_text)."""
    q = str(question).strip()
    return bool(_LONG_FORM.match(q)) or len(q.split()) > 150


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
# Multiple choice is recognised however it is typed: labels A) A. A: (A) [A] A- a) (a) 1) 1. i) (iv) "Option A:",
# with or without a space after the label, blank lines between options, markdown bullets or bold, options on their own
# lines or inline, or unlabelled options after an "Options:" line or under a question. Exactly 4 options -> the
# calibrated template ('mc'); any other number -> 'unsupported_mc' (relabelled A) B) C) ..., so the router escalates it).
_ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii"]
_LBL = r"[A-Ha-h]|[1-8]|viii|vii|vi|iv|v|iii|ii|i|VIII|VII|VI|IV|V|III|II|I"
_OPT_LINE = re.compile(
    r"^\s*(?:[-*•●○>]\s*)?(?:\*\*|__)?(?:(?i:option|choice)\s+)?"
    r"(?:[\(\[]\s*(?P<a>" + _LBL + r")\s*[\)\]]|(?P<b>" + _LBL + r")(?:\s*[\)\]]|[.:](?=\s|$)|\s*[-–—](?=\s)))"
    r"(?:\*\*|__)?\s*(?P<t>.*?)\s*$")
_INLINE = re.compile(
    r"(?:^|(?<=[\s:?;,]))(?:\*\*)?(?:\(\s*(?P<a>" + _LBL + r")\s*\)|\[\s*(?P<b>" + _LBL + r")\s*\]"
    r"|(?P<c>[A-Ha-h]|[1-8])\)|(?P<d>[A-H])[.:](?=\s))(?:\*\*)?")
_TAIL_LINE = re.compile(r"^\s*(?:answer with only the letter.*|(?:please\s+)?(?:choose|select|pick|mark|tick)\b.{0,40}"
                        r"\b(?:answer|option|one|choice)s?\b\W*|\(?(?:select|choose) (?:one|all that apply)\)?\W*"
                        r"|(?:answer|ans|your answer)\s*[:.\-]?\s*|_+)$", re.I)
_TAIL = re.compile(r"\n?\s*(answer with only the letter.*|choose (the )?(correct|best) (answer|option).*)$", re.I | re.S)
_OPTIONS_LABEL = re.compile(r"\s*(?:(?:answer\s+)?options|(?:answer\s+)?choices|select one|choose one)\s*:?\s*$", re.I)
_OPTIONS_HEAD = re.compile(r"^\s*(?:(?:answer\s+)?options|(?:answer\s+)?choices)\s*[:\-]?\s*(?P<rest>.*?)\s*$", re.I)
_CHOICE_CUE = re.compile(r"\?|\b(which|what|who|choose|select|identify|correct|true|false|following|best|options?|choices?)\b", re.I)


def _lbl_val(lbl):
    """(style, index) of an option label: letters a-h, digits 1-8 or roman i-viii."""
    if lbl.isdigit():
        return "d", int(lbl) - 1
    low = lbl.lower()
    if low in _ROMAN and low not in "abcdefgh":
        return "r", _ROMAN.index(low)
    return "a", ord(low) - 97


def _chain(marks):
    """Longest run of option marks starting at index 0 with consecutive indices of one style. marks: (style, idx, ...)."""
    for k, mk in enumerate(marks):
        if mk[1] != 0:
            continue
        run = [mk]
        for m2 in marks[k + 1:]:
            if m2[0] == mk[0] and m2[1] == len(run):
                run.append(m2)
            else:
                break
        if len(run) >= 2:
            return run
    return None


def _clean_opt(s):
    return re.sub(r"\s+", " ", str(s).replace("**", "").replace("__", "")).strip(" \t,;")


def _mc_from_lines(lines):
    marks = []
    for i, ln in enumerate(lines):
        m = _OPT_LINE.match(ln)
        if m:
            st, v = _lbl_val(m.group("a") or m.group("b"))
            marks.append((st, v, i, m.group("t")))
    for k in range(len(marks)):
        run = _chain(marks[k:])
        if not run:
            continue
        i0 = run[0][2]
        if any(m[2] > run[-1][2] for m in marks):
            continue                                          # more labelled lines follow: the options come later
        q = _OPTIONS_LABEL.sub("", "\n".join(lines[:i0])).strip()
        if not q:
            continue
        opts = []
        for j, (_s, _v, i, t) in enumerate(run):
            end = min([m[2] for m in marks if m[2] > i] + [len(lines)])
            opts.append(_clean_opt(" ".join([t] + lines[i + 1:end])))
        if not all(opts) or opts[-1].endswith("?"):
            continue
        if (run[0][0] != "a" or len(opts) != 4) and not _CHOICE_CUE.search(q):
            continue                                          # a numbered list under a statement is not multiple choice
        return q, opts
    return None


def _mc_inline(body):
    marks = []
    for m in _INLINE.finditer(body):
        lbl = m.group("a") or m.group("b") or m.group("c") or m.group("d")
        st, v = _lbl_val(lbl)
        marks.append((st, v, m.start(), m.end()))
    run = _chain(marks)
    if not run:
        return None
    q = _OPTIONS_LABEL.sub("", body[:run[0][2]]).strip()
    parts = [_clean_opt(body[run[j][3]:(run[j + 1][2] if j + 1 < len(run) else len(body))]) for j in range(len(run))]
    if not q or not all(parts) or "?" in parts[-1]:
        return None
    if (run[0][0] != "a" or len(parts) != 4) and not _CHOICE_CUE.search(q):
        return None
    return q, parts


def _mc_unlabelled(lines):
    # "Options: Venus, Mars, Jupiter, Saturn"  or  an "Options:" line followed by one option per line
    for i in range(len(lines) - 1, -1, -1):
        m = _OPTIONS_HEAD.match(lines[i])
        if not m or i == 0:
            continue
        q = "\n".join(lines[:i]).strip()
        rest = m.group("rest")
        items = re.split(r"\s*[,;|/]\s*|\s+or\s+", rest) if rest else lines[i + 1:]
        items = [_clean_opt(x) for x in items if _clean_opt(x)]
        if 2 <= len(items) <= 8 and q:
            return q, items
        return None
    # "Which planet is red? Options: Venus, Mars, Jupiter, Saturn" (options on the question's own line)
    last = lines[-1] if lines else ""
    m = re.search(r"(?:^|(?<=[\s?.:]))(?:answer\s+)?(?:options|choices)\s*[:\-]\s*(?P<rest>\S.*)$", last, re.I)
    if m:
        q = "\n".join(lines[:-1] + [last[:m.start()]]).strip()
        items = [_clean_opt(x) for x in re.split(r"\s*[,;|/]\s*|\s+or\s+", m.group("rest")) if _clean_opt(x)]
        if q and 2 <= len(items) <= 8:
            return q, items
    # a question ending in "?" followed by 3-8 short lines without labels
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].rstrip().endswith("?"):
            tail = [_clean_opt(x) for x in lines[i + 1:]]
            if 3 <= len(tail) <= 8 and all(0 < len(x) <= 100 and not x.endswith("?") for x in tail):
                return "\n".join(lines[:i + 1]).strip(), tail
            return None
    return None


def find_options(text):
    """(question, options) if the text is a multiple-choice question in any common format, else None."""
    body = normalize_prompt(text).replace("**", "").replace("__", "")
    lines = [ln for ln in body.split("\n") if ln.strip()]           # blank lines between options are allowed
    while len(lines) > 1 and _TAIL_LINE.match(lines[-1]):
        lines.pop()                                                  # "Choose the correct option", "Answer:", ...
    return _mc_from_lines(lines) or _mc_inline("\n".join(lines)) or _mc_unlabelled(lines)


def parse_free_text(text):
    """Turn what a user types into (prompt, kind, question, options).
    kind: 'mc' (4 options found -> calibrated MC template), 'unsupported_mc' (options found but not exactly 4),
    'numeric' or 'text' (plain question; decided from the question wording)."""
    t = normalize_prompt(text)
    if MC_PAT.match(t):
        m = MC_PAT.match(t)
        opts = [m.group(i) for i in (2, 3, 4, 5)]
        return t, "mc", m.group(1), opts
    found = find_options(t)
    if found:
        q, opts = found
        if len(opts) == 4:
            return build_prompt(q, opts), "mc", q, opts
        return q + "\n" + "\n".join("%s) %s" % (chr(65 + i), p) for i, p in enumerate(opts)), "unsupported_mc", q, opts
    body = _TAIL.sub("", t).strip()
    kind = "numeric" if (answer_type_of(body) == "numeric" and looks_quantitative(body)) else "text"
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
