"""
care_rtsignal.py -- the confidence signal of Rational Tuning (Zellinger & Thomson, TMLR 2025) for NON-multiple-choice rows:
after the small model's answer, ask "Is the proposed answer <answer> true? Answer only Y or N." and record P("Y").
(For multiple choice RT uses the maximum answer-choice probability, which care_optscore.csv already has.)
Greedy, one short call per row, top-20 log-probs. No Groq. Resumable (Ctrl+C safe).
Output: care_rtsignal.csv  (query, rt_answer, rt_pY, rt_pN, rt_mass)
USAGE: python3 -m care_collect.rtsignal --probe 5      # check, does not write
       python3 -m care_collect.rtsignal                # all in-distribution non-MC rows
"""
import argparse, math, os, re, time
import pandas as pd, requests
from care_collect import common as cc
from care_collect.paths import data_path

OUT = data_path("care_rtsignal.csv")
OPTS = {"temperature": 0, "seed": 42, "num_predict": 3}
YES = re.compile(r"^[\s\"'\*\(]*(y|yes)[\s\.\,\!\"'\*\)]*$", re.I)
NO = re.compile(r"^[\s\"'\*\(]*(n|no)[\s\.\,\!\"'\*\)]*$", re.I)


def short_answer(text, fmt):
    a = cc.parse_answer(text, fmt) if fmt == "numeric" else None
    if a is not None:
        return str(a)
    t = re.split(r"(?<=[.!?])\s", str(text).strip(), maxsplit=1)[0]
    return t[:200] if t else None


def p_yes(prompt):
    payload = {"model": cc.OLLAMA_MODEL, "prompt": prompt, "stream": False, "options": OPTS,
               "logprobs": True, "top_logprobs": 20}
    for attempt in range(3):
        try:
            r = requests.post(cc.OLLAMA_URL, json=payload, timeout=120)
            r.raise_for_status()
            for t in (r.json().get("logprobs") or []):
                py = pn = 0.0
                for x in (t.get("top_logprobs") or []):
                    tok, lp = str(x.get("token", "")), x.get("logprob")
                    if lp is None:
                        continue
                    if YES.match(tok):
                        py += math.exp(lp)
                    elif NO.match(tok):
                        pn += math.exp(lp)
                if py + pn > 0:
                    return py, pn
            return 0.0, 0.0
        except Exception as e:
            print("    (attempt %d failed: %s)" % (attempt + 1, type(e).__name__))
            time.sleep(2 * (attempt + 1))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", type=int, default=0)
    a = ap.parse_args()
    df = pd.read_csv(data_path("phaseB_unified_fmt.csv"))
    rows = df[(df.format != "mc_letter") & (df.ood == 0)].drop_duplicates("query")
    done = set(pd.read_csv(OUT)["query"]) if (os.path.exists(OUT) and not a.probe) else set()
    todo = rows[~rows["query"].isin(done)]
    if a.probe:
        todo = todo.sample(a.probe, random_state=1)
    print("non-MC rows %d; done %d; to do %d" % (len(rows), len(done), len(todo)), flush=True)
    out, t0 = [], time.time()
    for n, (_, r) in enumerate(todo.iterrows(), 1):
        ans = short_answer(r["small_answer_g"], r["format"])
        rec = {"query": r["query"], "rt_answer": ans, "rt_pY": float("nan"), "rt_pN": float("nan"), "rt_mass": 0.0}
        if ans:
            prompt = "%s\n\nProposed answer: %s\nIs the proposed answer %s true? Answer only Y or N." % (r["query"], ans, ans)
            res = p_yes(prompt)
            if res is None:
                continue
            rec.update(rt_pY=res[0], rt_pN=res[1], rt_mass=res[0] + res[1])
        out.append(rec)
        if a.probe:
            print("[%d] ans=%s pY=%.3f pN=%.3f  %.2fs/row" % (n, ans, rec["rt_pY"], rec["rt_pN"], (time.time() - t0) / n), flush=True)
        elif n % 50 == 0 or n == len(todo):
            old = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
            pd.concat([old, pd.DataFrame(out)]).drop_duplicates("query").to_csv(OUT, index=False)
            out = []
            el = time.time() - t0
            print("[%d/%d] saved; %.2fs/row; ~%.0f min left" % (n, len(todo), el / n, el / n * (len(todo) - n) / 60), flush=True)


if __name__ == "__main__":
    main()
