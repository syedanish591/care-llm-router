"""Defaults for the router. Override with environment variables or constructor arguments."""
import os

DEFAULT_TARGET = float(os.environ.get("CARE_TARGET", "0.15"))          # recommended default (see paper)
from care_collect.paths import ARTIFACT_DIR  # noqa: E402,F401  (project/artifacts unless CARE_ARTIFACTS is set)
EXTRA_PASSES = 3                                                          # permutations / samples per query
SC_TEMPERATURE = 0.7                                                      # same as care_selfcons.py
SC_SEEDS = (1000, 1001, 1002)                                             # same as care_selfcons.py
SECOND_MODEL = os.environ.get("CARE_SECOND_MODEL", "qwen/qwen3.8-27b")   # warning check (optional)
SECOND_MODEL_FALLBACK = "openai/gpt-oss-20b"
SMALL_TIMEOUT_S = 120
SMALL_RETRIES = 2                                                         # per small-model greedy call
LARGE_TIMEOUT_S = float(os.environ.get("CARE_LARGE_TIMEOUT", "60"))     # Groq read timeout per attempt
LARGE_MAX_RATE_WAIT_S = float(os.environ.get("CARE_LARGE_MAX_WAIT", "8"))  # never sleep longer on a 429
PARALLEL_SMALL_CALLS = int(os.environ.get("CARE_SMALL_WORKERS", "3"))    # set OLLAMA_NUM_PARALLEL to match
MAX_PROMPT_CHARS = int(os.environ.get("CARE_MAX_PROMPT_CHARS", "12000"))  # Phi-3-mini 4k context; longer -> large model
# Questions outside the certified populations (explanations; factual questions that contain a number), certified router
# only: "risk_check" (default) = text risk check, kept locally when confident, always labelled "not covered by the
# guarantee"; "escalate" = always send them to the large model.
OUTSIDE_POPULATION = os.environ.get("CARE_OUTSIDE_POPULATION", "risk_check")
# Short factual (text) questions at a target stricter than any text certificate (10%, 15%): "strictest" (default) = use the
# strictest text certificate (20%) and report that target with the answer; "escalate" = send them to the large model.
TEXT_BELOW_MIN = os.environ.get("CARE_TEXT_BELOW_MIN", "strictest")
ESCALATE_NOVEL = os.environ.get("CARE_ESCALATE_NOVEL", "0") == "1"       # escalate queries unlike any calibration query
TEXT_ARTIFACT_DIR = os.environ.get("CARE_TEXT_ARTIFACTS", os.path.join(os.path.dirname(ARTIFACT_DIR), "artifacts_v5t"))  # certified text answers (A7)
SHORT_SUFFIX = "\n\nAnswer with just the name or a few words, no explanation."          # A9
SHORT_TOKENS = 16
SHORT_SEEDS = (1000, 1001, 1002, 1003, 1004)
TEXT_SAMPLE_TOKENS = 64                                                   # text answers: length cap of the 3 samples (A7.1)
