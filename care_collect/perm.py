"""
care_perm.py -- option-permutation consistency signal for multiple-choice rows (Phase 2 test)
===========================================================================================
For a subset of multiple-choice questions, re-ask the small model with the options cyclically shifted
(3 shifts; the original order is the stored greedy answer), greedy decoding, then map each chosen letter back to
its option TEXT. Features: perm_agree (share of the 4 orders choosing the majority option), perm_nuniq,
perm_match_orig (share equal to the original-order answer), perm_unparsed.
Uses no ground truth and no Groq. Resumable. Output: care_perm.csv

USAGE: python3 -m care_collect.perm --probe 6      # timing check, does not write the file
       python3 -m care_collect.perm                # run (safe to stop/restart)
"""
import argparse, os, re, time
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import numpy as np, pandas as pd, requests
from care_collect import common as cc
from care_collect.paths import data_path

OUT = data_path("care_perm.csv")
N_IND, N_OOD = 300, 60
LET = "ABCD"
PAT = re.compile(r"^(.*?)\nA\) (.*)\nB\) (.*)\nC\) (.*)\nD\) (.*)\n(Answer with only the letter.*)$", re.S)


def parse_q(q):
    m = PAT.match(q)
    return (m.group(1), [m.group(i) for i in (2, 3, 4, 5)], m.group(6)) if m else None


def build(stem, opts, tail, shift):
    order = [(i + shift) % 4 for i in range(4)]           # position j shows original option order[j]
    body = "\n".join("%s) %s" % (LET[j], opts[order[j]]) for j in range(4))
    return "%s\n%s\n%s" % (stem, body, tail), order


def ask(prompt):
    payload = {"model": cc.OLLAMA_MODEL, "prompt": prompt, "stream": False, "options": cc.SMALL_OPTIONS}
    err = ""
    for _ in range(2):
        try:
            r = requests.post(cc.OLLAMA_URL, json=payload, timeout=120)
            if r.status_code >= 400 and "repeat limit" in r.text:
                return ""                                    # looping answer -> counts as unparsed
            r.raise_for_status()
            return r.json().get("response", "")
        except Exception as e:
            err = type(e).__name__
            time.sleep(2)
    print("    (ask failed: %s)" % err)
    return None


def run_row(r, pool):
    p = parse_q(r["query"])
    if p is None:
        return None
    stem, opts, tail = p
    jobs = [build(stem, opts, tail, s) for s in (1, 2, 3)]
    outs = [f.result() for f in [pool.submit(ask, j[0]) for j in jobs]]
    if any(o is None for o in outs):
        return None
    picks = []
    o0 = cc.parse_answer(r["small_answer_g"], "mc_letter")
    picks.append(opts[LET.index(str(o0).strip().upper())] if o0 and str(o0).strip().upper() in LET else None)
    for (_, order), o in zip(jobs, outs):
        a = cc.parse_answer(o, "mc_letter")
        picks.append(opts[order[LET.index(str(a).strip().upper())]] if a and str(a).strip().upper() in LET else None)
    valid = [x for x in picks if x is not None]
    top = Counter(valid).most_common(1)[0][1] if valid else 0
    return {"query": r["query"], "perm_agree": top / 4.0, "perm_nuniq": len(set(valid)) + (len(picks) - len(valid) > 0),
            "perm_match_orig": (sum(x == picks[0] for x in picks[1:]) / 3.0) if picks[0] is not None else 0.0,
            "perm_unparsed": (4 - len(valid)) / 4.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--all", action="store_true", help="all multiple-choice rows (resumes; skips done rows)")
    a = ap.parse_args()
    df = pd.read_csv(data_path("phaseB_unified.csv"))
    mc = df[df.format == "mc_letter"]
    rng = np.random.RandomState(7)
    ind = mc[mc.ood == 0]; ood = mc[mc.ood == 1]
    n_i, n_o = (10 ** 6, 10 ** 6) if a.all else (N_IND, N_OOD)
    sub = pd.concat([ind.iloc[rng.permutation(len(ind))[:n_i]], ood.iloc[rng.permutation(len(ood))[:n_o]]]).drop_duplicates("query")
    done = set(pd.read_csv(OUT)["query"]) if (os.path.exists(OUT) and not a.probe) else set()
    todo = sub[~sub["query"].isin(done)]
    if a.probe:
        todo = todo.sample(a.probe, random_state=1)
    print("Subset %d rows; done %d; to do %d (workers=%d)" % (len(sub), len(done), len(todo), a.workers))
    rows, t0 = [], time.time()
    with ThreadPoolExecutor(a.workers) as pool:
        for n, (_, r) in enumerate(todo.iterrows(), 1):
            res = run_row(r, pool)
            if res is None:
                continue
            rows.append(res)
            if a.probe:
                print("[%d/%d] agree=%.2f nuniq=%d  %.1fs/row" % (n, len(todo), res["perm_agree"], res["perm_nuniq"], (time.time() - t0) / n))
            elif n % 10 == 0 or n == len(todo):
                old = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
                pd.concat([old, pd.DataFrame(rows)]).drop_duplicates("query").to_csv(OUT, index=False)
                rows = []
                el = time.time() - t0
                print("[%d/%d] saved; %.1fs/row; ~%.0f min left" % (n, len(todo), el / n, el / n * (len(todo) - n) / 60))
    if a.probe:
        print("\nProbe done. Estimated full run: %.0f min for %d rows." % ((time.time() - t0) / a.probe * len(sub) / 60, len(sub)))


if __name__ == "__main__":
    main()
