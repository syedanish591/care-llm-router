"""Does Ollama really run 3 requests at once? Prints serial vs parallel time for the same 6 samples."""
import time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, requests
import care_common as cc

q = pd.read_csv("phaseB_unified.csv").query("format == 'numeric'")["query"].iloc[5]


def one(seed):
    t = time.time()
    r = requests.post(cc.OLLAMA_URL, json={"model": cc.OLLAMA_MODEL, "prompt": q, "stream": False,
        "options": {"temperature": 0.7, "seed": seed, "num_predict": 200}}, timeout=120)
    r.raise_for_status()
    return time.time() - t

t0 = time.time(); [one(i) for i in range(6)]; serial = time.time() - t0
t0 = time.time()
with ThreadPoolExecutor(3) as p:
    list(p.map(one, range(6)))
par = time.time() - t0
print("6 samples serial: %.1fs | 3 at a time: %.1fs | speed-up x%.2f" % (serial, par, serial / par))
print("x1.0 = no parallelism (set OLLAMA_NUM_PARALLEL); x2+ = parallel works")
