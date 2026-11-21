"""
care_optscore.py -- idea 2: OPTION SCORING for multiple-choice rows.
For each MC question and each of 4 option orders (original + 3 cyclic shifts), ask the small model for ONE
answer token (greedy) and read its top-20 token log-probs. Probability for each letter A-D is summed over token
spellings ("B", " B", "(B", "B)", "B." ...), then mapped back to the ORIGINAL option it shows.
Saves raw per-order probabilities so features can be built later. No Groq. Resumable (Ctrl+C safe).
Output: care_optscore.csv  columns: query, for s in 0..3: s{s}_p{A..D} (prob of ORIGINAL option A..D), s{s}_mass (prob on letters)
USAGE: python3 -m care_collect.optscore --probe 5     # check that letters are captured, does not write
       python3 -m care_collect.optscore               # all multiple-choice rows (in-dist + OOD)
"""
import argparse, math, os, re, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, requests
from care_collect import common as cc
from care_collect.paths import data_path
from care_collect.perm import parse_q, build, LET

OUT = data_path("care_optscore.csv")
OPTS = {"temperature": 0, "seed": 42, "num_predict": 3}
TOK = re.compile(r"^[\s\(\[\*\"']*([ABCD])[\s\)\]\.\:\*\"',]*$")


def letter_probs(prompt):
    payload = {"model": cc.OLLAMA_MODEL, "prompt": prompt, "stream": False, "options": OPTS,
               "logprobs": True, "top_logprobs": 20}
    for attempt in range(3):
        try:
            r = requests.post(cc.OLLAMA_URL, json=payload, timeout=120)
            r.raise_for_status()
            lps = r.json().get("logprobs") or []
            # first generated position whose top-k contains a letter token
            for t in lps:
                top = t.get("top_logprobs") or []
                p = {L: 0.0 for L in LET}
                for x in top:
                    m = TOK.match(str(x.get("token", "")))
                    if m and x.get("logprob") is not None:
                        p[m.group(1)] += math.exp(x["logprob"])
                if sum(p.values()) > 0:
                    return p
            return {L: 0.0 for L in LET}
        except Exception as e:
            print("    (attempt %d failed: %s)" % (attempt + 1, type(e).__name__))
            time.sleep(2 * (attempt + 1))
    return None


def run_row(r, pool):
    p = parse_q(r["query"])
    if p is None:
        return None
    stem, opts, tail = p
    jobs = [build(stem, opts, tail, s) for s in (0, 1, 2, 3)]
    outs = [f.result() for f in [pool.submit(letter_probs, j[0]) for j in jobs]]
    if any(o is None for o in outs):
        return None
    row = {"query": r["query"]}
    for s, ((_, order), pr) in enumerate(zip(jobs, outs)):
        orig = [0.0] * 4
        for j in range(4):
            orig[order[j]] = pr[LET[j]]          # letter at position j shows original option order[j]
        for k in range(4):
            row["s%d_p%s" % (s, LET[k])] = orig[k]
        row["s%d_mass" % s] = sum(orig)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    if not cc.logprobs_supported():
        raise SystemExit("This Ollama build does not return token log-probs.")
    df = pd.read_csv(data_path("phaseB_unified.csv"))
    mc = df[df.format == "mc_letter"].drop_duplicates("query")
    done = set(pd.read_csv(OUT)["query"]) if (os.path.exists(OUT) and not a.probe) else set()
    todo = mc[~mc["query"].isin(done)]
    if a.probe:
        todo = todo.sample(a.probe, random_state=1)
    print("MC rows %d; done %d; to do %d" % (len(mc), len(done), len(todo)))
    rows, t0 = [], time.time()
    with ThreadPoolExecutor(a.workers) as pool:
        for n, (_, r) in enumerate(todo.iterrows(), 1):
            res = run_row(r, pool)
            if res is None:
                continue
            rows.append(res)
            if a.probe:
                avg = [sum(res["s%d_p%s" % (s, L)] for s in range(4)) / 4 for L in LET]
                print("[%d/%d] avg %s  letter-mass %s  %.1fs/row" % (n, len(todo), " ".join("%s=%.2f" % (L, v) for L, v in zip(LET, avg)),
                      " ".join("%.2f" % res["s%d_mass" % s] for s in range(4)), (time.time() - t0) / n))
            elif n % 20 == 0 or n == len(todo):
                old = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
                pd.concat([old, pd.DataFrame(rows)]).drop_duplicates("query").to_csv(OUT, index=False)
                rows = []
                el = time.time() - t0
                print("[%d/%d] saved; %.1fs/row; ~%.0f min left" % (n, len(todo), el / n, el / n * (len(todo) - n) / 60))
    if a.probe:
        print("\nProbe done. Estimated full run: %.0f min for %d rows." % ((time.time() - t0) / max(a.probe, 1) * len(mc) / 60, len(mc)))


if __name__ == "__main__":
    main()
