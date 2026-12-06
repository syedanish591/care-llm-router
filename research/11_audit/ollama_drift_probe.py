"""Audit check: has the local model's output drifted since certification (Ollama 0.40.15 at collection)?

Re-asks N fresh test questions with the frozen greedy settings and compares the answers with the ones stored at
collection time (rows.jsonl `small_answer_g`). No labels are read. Writes research/11_audit/drift_probe.json.

    python3 research/11_audit/ollama_drift_probe.py [N]
"""
import json
import os
import random
import sys

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from care_collect import common as cc  # noqa: E402

FR = os.path.join(ROOT, "research", "6_frozen", "fresh")


def main(n=30):
    rows = [json.loads(l) for l in open(os.path.join(FR, "rows.jsonl")) if l.strip()]
    rows = [r for r in rows if r["split"] == "test" and not r.get("B") and isinstance(r.get("small_answer_g"), str)]
    draw = pd.read_csv(os.path.join(FR, "draw_test.csv"), usecols=["qid", "prompt"]).set_index("qid")["prompt"]
    rng = random.Random(20261206)
    mc = [r for r in rows if r["fmtk"] == "mc"]; nm = [r for r in rows if r["fmtk"] == "nonmc"]
    pick = rng.sample(mc, n // 2) + rng.sample(nm, n - n // 2)
    version = requests.get(cc.OLLAMA_URL.replace("/api/generate", "/api/version"), timeout=10).json().get("version")
    out = []
    for r in pick:
        text, lat, ex = cc.call_small_model(draw[r["qid"]])
        fmt = "mc_letter" if r["fmtk"] == "mc" else "numeric"
        same_text = text == r["small_answer_g"]
        same_ans = cc.parse_answer(text, fmt) == cc.parse_answer(r["small_answer_g"], fmt)
        dlp = abs((ex.get("lp_mean") or 0) - (r.get("lp_mean") or 0))
        out.append({"qid": r["qid"], "fmtk": r["fmtk"], "same_text": same_text, "same_answer": same_ans, "lp_mean_diff": dlp})
        print("%-6s same_text=%-5s same_answer=%-5s |lp_mean diff|=%.4f" % (r["fmtk"], same_text, same_ans, dlp), flush=True)
    s = {"ollama_version_now": version, "frozen_version": "0.40.15", "n": len(out),
         "same_text": sum(o["same_text"] for o in out), "same_answer": sum(o["same_answer"] for o in out),
         "rows": out}
    json.dump(s, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "drift_probe.json"), "w"), indent=1)
    print("Ollama now %s (frozen 0.40.15): identical text %d/%d, identical parsed answer %d/%d"
          % (version, s["same_text"], s["n"], s["same_answer"], s["n"]))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 30)
