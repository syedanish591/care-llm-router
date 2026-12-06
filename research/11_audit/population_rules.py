"""Audit: design check for the serving population filter (question text only; no labels are read).

Rules (care_router.features): looks_quantitative(q) for numeric questions, looks_long_form(q) for text questions.
Design data: development questions and pool questions NOT drawn for calibration/test. Verification: the fresh draws
(question texts only), run once after the rules were fixed.

    python3 research/11_audit/population_rules.py design
    python3 research/11_audit/population_rules.py verify
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from care_router.features import answer_type_of, format_of, looks_long_form, looks_quantitative  # noqa: E402

F6 = os.path.join(ROOT, "research", "6_frozen")
F9 = os.path.join(ROOT, "research", "9_text")


def drawn(folder):
    return set().union(*[set(pd.read_csv(os.path.join(folder, "fresh", "draw_%s.csv" % s), usecols=["qid"]).qid)
                         for s in ("calibration", "test", "reserved")])


def report(name, qs, want):
    qs = [q for q in qs if isinstance(q, str)]
    got = [want(q) for q in qs]
    bad = [q for q, g in zip(qs, got) if not g]
    print("%-58s %6d questions | rule agrees %6d | disagrees %4d" % (name, len(qs), len(qs) - len(bad), len(bad)))
    for q in bad[:6]:
        print("      e.g. %r" % q[:150])
    return len(bad)


def numeric_member(q):            # certified numeric questions must stay numeric and pass the filter
    return format_of(q) == "nonmc" and answer_type_of(q) == "numeric" and looks_quantitative(q)


def text_member(q):               # certified text questions must stay text and pass the filter
    return format_of(q) == "nonmc" and answer_type_of(q) == "substring" and not looks_long_form(q)


def design():
    dev = pd.read_csv(os.path.join(ROOT, "data", "phaseB_unified.csv"), usecols=["query", "format", "tier"])
    report("dev numeric (GSM8K + arithmetic)", dev[dev.format == "numeric"]["query"], numeric_member)
    report("dev factual (substring)", dev[dev.format == "substring"]["query"], text_member)
    pool = pd.read_csv(os.path.join(F6, "pool", "pool_dedup.csv"), usecols=["qid", "prompt", "stratum"])
    pool = pool[~pool.qid.isin(drawn(F6))]
    for s in ("GSM8K_train", "Arithmetic", "GSM8K_test_unused"):
        report("pool not drawn: %s" % s, pool[pool.stratum == s]["prompt"], numeric_member)
    tdev = pd.read_csv(os.path.join(F9, "dev", "dev_questions.csv"), usecols=["prompt"])
    report("text dev (TriviaQA train)", tdev["prompt"], text_member)
    tp = pd.read_csv(os.path.join(F9, "pool", "fresh_pool_dedup.csv"), usecols=["qid", "prompt", "is_text"])
    tp = tp[~tp.qid.isin(drawn(F9))]
    report("text pool not drawn (is_text)", tp[tp.is_text]["prompt"], text_member)
    # what the old digit rule sent to the numeric path: TriviaQA factual questions with a number in them
    tq = pd.read_parquet(os.path.join(F9, "pool", "triviaqa_train.parquet"), columns=["question"])["question"].astype(str)
    dig = [q for q in tq if format_of(q) == "nonmc" and answer_type_of(q) == "numeric"]
    n_q = sum(looks_quantitative(q) for q in dig)
    print("TriviaQA questions the digit rule calls numeric: %d; still numeric under the filter: %d; now outside both "
          "populations (escalated): %d" % (len(dig), n_q, len(dig) - n_q))
    for q in [q for q in dig if looks_quantitative(q)][:8]:
        print("      still numeric: %r" % q[:120])


def verify():
    bad = 0
    for s in ("calibration", "test"):
        d = pd.read_csv(os.path.join(F6, "fresh", "draw_%s.csv" % s), usecols=["prompt", "format"])
        bad += report("FRESH %s numeric draw" % s, d[d.format != "mc_letter"]["prompt"], numeric_member)
        bad += report("FRESH %s MC draw stays MC" % s, d[d.format == "mc_letter"]["prompt"], lambda q: True)
        t = pd.read_csv(os.path.join(F9, "fresh", "draw_%s.csv" % s), usecols=["prompt"])
        bad += report("FRESH %s text draw" % s, t["prompt"], text_member)
    print("certified questions the filter would remove or re-type: %d" % bad)


if __name__ == "__main__":
    {"design": design, "verify": verify}[sys.argv[1]]()
