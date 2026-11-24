"""Shared paths, fixed constants and the text grader for amendment A7 (research/9_text/TEXT_PROTOCOL.md)."""
import os
import re
import string
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "6_frozen"))
from common import ROOT, register, sha256, text_sha  # noqa: E402,F401

POOL_DIR = os.path.join(HERE, "pool")
DEV_DIR = os.path.join(HERE, "dev")
FRESH_DIR = os.path.join(HERE, "fresh")
RESULTS_DIR = os.path.join(HERE, "results")
LOG_DIR = os.path.join(HERE, "logs")
ARTIFACTS = os.path.join(ROOT, "artifacts_v5t")
SEALED_LABELS = os.path.join(FRESH_DIR, "labels_sealed.jsonl")
for d in (POOL_DIR, DEV_DIR, FRESH_DIR, RESULTS_DIR, LOG_DIR):
    os.makedirs(d, exist_ok=True)

TRIVIAQA = {"repo": "mandarjoshi/trivia_qa", "config": "rc.nocontext", "revision": "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f"}
SEEDS = {"dev_draw": 27111, "fresh_draw": 27112, "cal_test_split": 27114, "audit": 27115, "processing_order": 27117}
SIZES = {"dev": 1200, "calibration": 1000, "test": 1000, "reserved": 30, "test_fallback": 600}
DEDUP_TAU = 0.80
# A8: the text component is certified on Ollama 0.40.18 (multiple choice and numeric: 0.40.15, frozen_config.json). Same model digest.
TEXT_OLLAMA_SERVER = "0.40.18"
DELTA_TEXT = 1.0 / 30
ALPHAS = (0.10, 0.15, 0.20)

sys.path.insert(0, ROOT)
from care_router.features import text_normalize as normalize  # noqa: E402  (same function the router uses for B3)


def grade(answer_text, aliases):
    """Pre-registered grader (A7 section 2): correct iff a normalised alias occurs as a whole-word sequence in the
    normalised answer. Returns True (correct) / False (wrong)."""
    a = " %s " % normalize(answer_text)
    for al in aliases:
        n = normalize(al)
        if n and (" %s " % n) in a:
            return True
    return False


def is_text_question(q):
    """P_text membership: the served router's own classification (format_of == nonmc, answer_type_of == substring)."""
    sys.path.insert(0, ROOT)
    from care_router.features import answer_type_of, format_of
    return format_of(q) == "nonmc" and answer_type_of(q) == "substring"
