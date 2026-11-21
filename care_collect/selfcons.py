"""
care_selfcons.py -- self-consistency signal (extra feature; labels and greedy answers are NOT touched)
=======================================================================================================
For a stratified subset of questions, sample K extra answers from the small model (temperature 0.7,
same 768-token cap) and record how much they agree. Output: care_selfcons.csv (one row per query,
resumable). Uses NO ground truth and NO large model, so it needs no Groq quota.

Features written:  sc_agree (share of samples equal to the majority answer), sc_nuniq (distinct answers),
                   sc_match_greedy (share equal to the stored greedy answer), sc_unparsed (share with no answer)

USAGE:  python3 -m care_collect.selfcons --probe 20     # timing check on 20 rows (does not write the main file)
        python3 -m care_collect.selfcons                # full subset run (safe to stop and restart)
        python3 -m care_collect.selfcons --k 3 --workers 3
Start Ollama with OLLAMA_NUM_PARALLEL=3 for the parallel speed-up (works serially otherwise).
"""
import argparse, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import numpy as np, pandas as pd, requests
from care_collect import common as cc
from care_collect.paths import data_path

OUT = data_path("care_selfcons.csv")
N_TRAIN = 400
N_OOD = 100


def subset(df, n_ood=N_OOD):
    rng = np.random.RandomState(42)
    parts = [df[df.split.isin(["val", "test"])]]
    for name, n in (("train", N_TRAIN), ("ood", n_ood)):
        d = df[df.split == name]
        parts.append(d.iloc[rng.permutation(len(d))[:n]])
    return pd.concat(parts).drop_duplicates("query")


def key(text, fmt):
    a = cc.parse_answer(text, fmt)
    if a is None:
        if fmt == "substring" and str(text).strip():
            return re.sub(r"\W+", " ", str(text).lower()).strip()[:60]
        return None
    return str(a).strip().lower()


def sample(query, seed):
    payload = {"model": cc.OLLAMA_MODEL, "prompt": query, "stream": False,
               "options": {"temperature": 0.7, "seed": seed, "num_predict": 768}}
    for attempt in range(2):
        try:
            r = requests.post(cc.OLLAMA_URL, json=payload, timeout=120)
            if r.status_code >= 400 and "repeat limit" in r.text:
                return ""        # Ollama aborted a looping generation: that IS a (degenerate) sample, count it as unparsed
            if r.status_code >= 400:
                err = "HTTP %d: %s" % (r.status_code, r.text.strip().replace("\n", " ")[:160])
                time.sleep(3)
                continue
            return r.json().get("response", "")
        except Exception as e:
            err = "%s: %s" % (type(e).__name__, str(e)[:100])
            time.sleep(2)
    print("    (sample failed: %s)" % err)
    return None


def run_row(r, k, pool):
    futs = [pool.submit(sample, r["query"], 1000 + i) for i in range(k)]
    outs = [f.result() for f in futs]
    if any(o is None for o in outs):
        return None
    keys = [key(o, r["format"]) for o in outs]
    gk = key(r["small_answer_g"], r["format"])
    valid = [x for x in keys if x is not None]
    top = Counter(valid).most_common(1)[0][1] if valid else 0
    return {"query": r["query"], "sc_agree": top / float(k), "sc_nuniq": len(set(valid)) + (len(keys) - len(valid) > 0),
            "sc_match_greedy": (sum(x == gk for x in keys) / float(k)) if gk is not None else 0.0,
            "sc_unparsed": (len(keys) - len(valid)) / float(k), "sc_k": k}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--rest-nonmc", action="store_true", help="also sample ALL remaining non-multiple-choice rows (the format-aware model uses sc_* only there)")
    ap.add_argument("--nonmc-only", action="store_true", help="ONLY the non-multiple-choice in-distribution rows (skips everything else)")
    ap.add_argument("--probe", type=int, default=0)
    ap.add_argument("--all-ood", action="store_true", help="also sample ALL held-out ARC rows (resumes; skips done rows)")
    a = ap.parse_args()
    df = pd.read_csv(data_path("phaseB_unified.csv"))
    sub = subset(df, 10 ** 6 if a.all_ood else N_OOD)
    if a.rest_nonmc:
        sub = pd.concat([sub, df[(df.format != "mc_letter") & (df.ood == 0)]]).drop_duplicates("query")
    if a.nonmc_only:
        sub = df[(df.format != "mc_letter") & (df.ood == 0)].drop_duplicates("query")
    done = set(pd.read_csv(OUT)["query"]) if (os.path.exists(OUT) and not a.probe) else set()
    todo = sub[~sub["query"].isin(done)]
    if a.probe:
        todo = todo.sample(a.probe, random_state=1)
    print("Subset %d rows; already done %d; to do %d (K=%d, workers=%d)" % (len(sub), len(done), len(todo), a.k, a.workers))
    rows, t0 = [], time.time()
    with ThreadPoolExecutor(a.workers) as pool:
        for n, (_, r) in enumerate(todo.iterrows(), 1):
            res = run_row(r, a.k, pool)
            if res is None:
                continue
            rows.append(res)
            if a.probe:
                print("[%d/%d] agree=%.2f nuniq=%d  %.1fs/row" % (n, len(todo), res["sc_agree"], res["sc_nuniq"], (time.time() - t0) / n))
            elif n % 10 == 0 or n == len(todo):
                new = pd.DataFrame(rows)
                old = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
                pd.concat([old, new]).drop_duplicates("query").to_csv(OUT, index=False)
                rows = []
                el = time.time() - t0
                print("[%d/%d] saved; %.1fs/row; ~%.0f min left" % (n, len(todo), el / n, el / n * (len(todo) - n) / 60))
    if a.probe:
        print("\nProbe done. Estimated full run: %.0f min for %d rows." % ((time.time() - t0) / a.probe * len(sub) / 60, len(sub)))


if __name__ == "__main__":
    main()
