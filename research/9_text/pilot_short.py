"""EXPLORATORY pilot on development questions only (no fresh data exists): does a short-answer agreement signal
separate right from wrong better than the current features? Writes dev/pilot_short.jsonl. Not part of any certificate."""
import json, os, sys, time
import pandas as pd, requests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tcommon import DEV_DIR, ROOT  # noqa
from care_collect import common as cc  # noqa
from care_router import config  # noqa
SUFFIX = "\n\nAnswer with just the name or a few words, no explanation."
OUT = os.path.join(DEV_DIR, "pilot_short.jsonl")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 150

def gen(prompt, temp, seed, n=16):
    o = {"temperature": temp, "num_predict": n}
    if seed is not None:
        o["seed"] = seed
    r = requests.post(cc.OLLAMA_URL, json={"model": cc.OLLAMA_MODEL, "prompt": prompt, "stream": False, "options": o}, timeout=120)
    r.raise_for_status()
    return r.json().get("response", "").strip()

q = pd.read_csv(os.path.join(DEV_DIR, "dev_questions.csv")).head(N)
done = set(json.loads(l)["qid"] for l in open(OUT)) if os.path.exists(OUT) else set()
t0 = time.time()
for i, (_, r) in enumerate(q.iterrows(), 1):
    if r["qid"] in done:
        continue
    p = r["prompt"] + SUFFIX
    rec = {"qid": r["qid"], "short_g": gen(p, 0.0, 42), "short_s": [gen(p, 0.7, s) for s in (1000, 1001, 1002, 1003, 1004)]}
    open(OUT, "a").write(json.dumps(rec) + "\n")
    if i % 10 == 0:
        print("[%d/%d] %.1fs/question" % (i, N, (time.time() - t0) / i), flush=True)
print("PILOT_DONE", flush=True)
