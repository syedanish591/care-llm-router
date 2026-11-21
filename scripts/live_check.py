"""Live smoke test of the CARE router with the real local Phi-3-mini (no Groq: escalations fall back to the small model).
Usage (from the project folder): python3 -m scripts.live_check [--large]"""
import json, sys, time
USE_LARGE = "--large" in sys.argv
from care_router import CareRouter
from care_router.features import build_prompt

r = CareRouter.load()
print(json.dumps({"warmup": r.warmup(), "health": r.health()}))
cases = [
    ("What is 17 * 23?", None),
    ("A shop sells pens at $3 each. Riya buys 4 pens and pays with a $20 note. How much change does she get?", None),
    ("What is the capital of Australia?", None),
    (build_prompt("Which planet is known as the red planet?", ["Venus", "Mars", "Jupiter", "Saturn"]), None),
    (build_prompt("Which of the following is a prime number?", ["21", "27", "29", "33"]), None),
    (build_prompt("Which treaty ended the Thirty Years' War?", ["Treaty of Utrecht", "Peace of Westphalia", "Treaty of Versailles", "Treaty of Tordesillas"]), None),
    ("A train travels 240 km in 3 hours, then 180 km in 2 hours. What is its average speed for the whole journey in km/h?", None),
]
for target in ((0.15, 0.10) if USE_LARGE else (0.15,)):
    for q, _ in cases:
        t = time.time()
        res = r.route(q, target=target, use_large=USE_LARGE, second_opinion=USE_LARGE)
        print(json.dumps({k: res.get(k) for k in ["target", "format", "lane", "decision", "answered_by", "second_opinion", "large_error", "answer", "novel_query", "small_error", "risk_stage1", "risk_stage2",
                                                   "composite", "threshold", "small_calls", "uncertain", "warning", "timings", "answer_text"]}, default=str))
