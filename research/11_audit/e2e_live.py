"""Audit end-to-end check against a RUNNING CARE service (real Phi-3-mini; Groq only if the service has a key).

    CARE_ARTIFACTS=artifacts_v5f python3 -m uvicorn care_service.app:app --host 127.0.0.1 --port 8011   # in another shell
    python3 research/11_audit/e2e_live.py http://127.0.0.1:8011  > research/11_audit/e2e_<name>.json

Checks real outputs (not only status codes): the lane each question takes, who answered, the parsed answer, the layout
the chat page uses, and the host guard. Prints one JSON object per case."""
import json
import sys
import time

import requests

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8011").rstrip("/")
CASES = [
    ("mc4", "Which planet is known as the red planet?\nA) Venus\nB) Mars\nC) Jupiter\nD) Saturn", 0.15),
    ("mc4_messy", "On termination j will have the value\n\nA) 4\n\nB)8\n\nC) 9\n\nD) 6720", 0.15),
    ("mc3", "Which is a mammal?\nA) Shark\nB) Dolphin\nC) Trout", 0.15),
    ("arith", "What is 17 * 23?", 0.15),
    ("word_problem", "A shop sells pens at $3 each. Riya buys 4 pens and pays with a $20 note. How much change does she get?", 0.15),
    ("fact_15", "What is the capital of Australia?", 0.15),
    ("fact_20", "What is the capital of Australia?", 0.20),
    ("fact_with_digit", "Which 1960s band sang Yellow Submarine?", 0.20),
    ("explain", "Explain gradient descent", 0.20),
    ("empty", "   ", 0.15),
]


def main():
    out = {"base": BASE, "health": requests.get(BASE + "/health", timeout=30).json(), "cases": []}
    for name, msg, tgt in CASES:
        t = time.time()
        r = requests.post(BASE + "/chat", json={"message": msg, "target": tgt, "fast": False}, timeout=180)
        d = r.json()
        det = d.get("details") or {}
        rec = {"case": name, "target": tgt, "http": r.status_code, "seconds": round(time.time() - t, 1),
               "question_type": d.get("question_type"), "layout": d.get("layout"), "reply": (d.get("reply") or "")[:120],
               "answered_by": d.get("answered_by"), "decision": det.get("decision"), "lane": det.get("lane"),
               "small_calls": det.get("small_calls"), "notes": d.get("notes"), "error": d.get("error")}
        out["cases"].append(rec)
        print(json.dumps(rec), flush=True)
    bad = requests.get(BASE + "/targets", headers={"host": "attacker.example"}, timeout=10)
    out["host_guard_status"] = bad.status_code
    print(json.dumps({"host_guard_status": bad.status_code}))
    print(json.dumps({"summary": {k: v for k, v in out.items() if k != "cases"}}, default=str))


if __name__ == "__main__":
    main()
