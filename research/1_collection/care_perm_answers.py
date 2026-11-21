"""
care_perm_answers.py -- re-run the option-permutation pass for multiple-choice rows and SAVE each pick,
so we can test "answer with the majority option" (idea 1). Same prompts/decoding as care_perm.py.
Output: care_perm_answers.csv  (query, pick0..pick3 = option TEXT chosen under original + 3 shifts,
        maj_letter = majority option mapped back to the ORIGINAL letter, tie flag)
Uses no Groq. Resumable (safe to stop and restart).
USAGE: python3 care_perm_answers.py --probe 5     # timing check, does not write
       python3 care_perm_answers.py --differs     # only rows where the stored features say the majority differs (fast)
       python3 care_perm_answers.py               # all multiple-choice rows
"""
import argparse, os, time
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import numpy as np, pandas as pd
import care_common as cc
from care_perm import parse_q, build, ask, LET

OUT = "care_perm_answers.csv"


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
    cnt = Counter(valid).most_common()
    tie = len(cnt) > 1 and cnt[0][1] == cnt[1][1]
    maj = picks[0] if (tie and picks[0] is not None) else (cnt[0][0] if cnt else None)   # tie -> keep original answer
    return {"query": r["query"], "pick0": picks[0], "pick1": picks[1], "pick2": picks[2], "pick3": picks[3],
            "maj_letter": LET[opts.index(maj)] if maj is not None else "", "tie": int(tie)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--differs", action="store_true")
    a = ap.parse_args()
    df = pd.read_csv("phaseB_unified.csv")
    mc = df[df.format == "mc_letter"].drop_duplicates("query")
    if a.differs:
        pf = pd.read_csv("care_perm.csv").drop_duplicates("query")
        pf = pf[np.round(pf.perm_agree * 4) > 1 + np.round(pf.perm_match_orig * 3)]
        mc = mc[mc["query"].isin(set(pf["query"]))]
    done = set(pd.read_csv(OUT)["query"]) if (os.path.exists(OUT) and not a.probe) else set()
    todo = mc[~mc["query"].isin(done)]
    if a.probe:
        todo = todo.sample(a.probe, random_state=1)
    print("rows %d; done %d; to do %d" % (len(mc), len(done), len(todo)))
    rows, t0 = [], time.time()
    with ThreadPoolExecutor(a.workers) as pool:
        for n, (_, r) in enumerate(todo.iterrows(), 1):
            res = run_row(r, pool)
            if res is None:
                continue
            rows.append(res)
            if a.probe:
                print("[%d/%d] %s  %.1fs/row" % (n, len(todo), res["maj_letter"], (time.time() - t0) / n))
            elif n % 10 == 0 or n == len(todo):
                old = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
                pd.concat([old, pd.DataFrame(rows)]).drop_duplicates("query").to_csv(OUT, index=False)
                rows = []
                el = time.time() - t0
                print("[%d/%d] saved; %.1fs/row; ~%.0f min left" % (n, len(todo), el / n, el / n * (len(todo) - n) / 60))


if __name__ == "__main__":
    main()
