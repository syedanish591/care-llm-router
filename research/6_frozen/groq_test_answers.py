"""Large-model answers for the fresh TEST questions (system accuracy and the all-large baseline only; never used by the
certificate). Run it yourself with "scripts/Get large-model test answers.command" (the key is typed hidden, never saved).

    GROQ_API_KEY=... python3 research/6_frozen/groq_test_answers.py

Same request body as serving (care_router.clients.LargeModelClient). Resumable; a failing question is retried in later
runs, at most 3 attempts in total; after that it counts as unanswered (a served fallback). Writes fresh/large_answers.jsonl."""
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FRESH_DIR, register  # noqa: E402
from care_router.clients import LargeModelClient, LargeModelUnavailable  # noqa: E402

OUT = os.path.join(FRESH_DIR, "large_answers.jsonl")


def main():
    if not os.environ.get("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY is not set for this run.")
    test = pd.read_csv(os.path.join(FRESH_DIR, "draw_test.csv"))
    prev = {}
    if os.path.exists(OUT):
        for l in open(OUT):
            if l.strip():
                r = json.loads(l); prev[r["qid"]] = r
    todo = [r for _, r in test.iterrows() if r.qid not in prev or (prev[r.qid].get("answer") is None and prev[r.qid].get("attempts", 0) < 3)]
    print("test questions %d; still to answer %d" % (len(test), len(todo)), flush=True)
    client = LargeModelClient(max_wait_s=30)
    for n, r in enumerate(todo, 1):
        att = prev.get(r.qid, {}).get("attempts", 0) + 1
        rec = {"qid": r.qid, "attempts": att, "answer": None}
        try:
            text, lat, ex = client.answer(r.prompt)
            rec.update(answer=text, latency=lat, **ex)
        except LargeModelUnavailable as e:
            rec["error"] = str(e)[:120]
            if "daily quota" in str(e) or "rejected the API key" in str(e):
                print("stopping: %s (progress saved; run again later)" % e); break
        with open(OUT, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if n % 25 == 0:
            print("[%d/%d]" % (n, len(todo)), flush=True)
        time.sleep(0.5)
    register("groq_test_answers", "research/6_frozen/groq_test_answers.py (key typed hidden)", outputs=[OUT])


if __name__ == "__main__":
    main()
