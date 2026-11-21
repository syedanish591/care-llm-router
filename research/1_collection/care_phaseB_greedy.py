"""
care_phaseB_greedy.py -- one DETERMINISTIC small-model pass over every row
==========================================================================
WHY  With Ollama's default sampling, re-running the same query gave a different
     correct/wrong outcome 29% of the time (46% both-correct, 25% both-wrong,
     29% flip), so single-run labels were partly a coin flip. A deployed router
     should use a deterministic small model anyway, so we re-run once with greedy
     decoding (temperature 0, fixed seed) and use THAT as the label source.

WHAT For every row in care_full_results.csv AND care_ood_arc.csv that is not already
     a greedy row, call the small model (local Ollama, NO Groq) and record
         small_answer_g, small_correct_g, small_latency_g, lp_mean, lp_min,
         lp_first5_mean, lp_ntokens, small_prompt_tokens, small_completion_tokens,
         label_g = (greedy small answer wrong) AND (stored large answer correct)
     The stored large answer is reused (graded with the fixed grader) -- no Groq call.

OUTPUT  care_greedy_small.csv  (separate file keyed by `query`; cannot collide with the
        Groq collector that appends to care_full_results.csv)

SAFETY  * startup determinism probe: 20 queries run twice; warns if greedy is not stable
        * empty answers are never saved; 5 consecutive failures stop the run
        * atomic checkpoints, resumable, Ctrl+C is safe

USAGE   python3 care_phaseB_greedy.py [--limit N] [--skip-probe]
TIME    about 2-2.5 hours for ~1,700 rows (local only)
"""

import os
import sys
import time
import pandas as pd

import care_common as cc

MAIN = "care_full_results.csv"
ARC = "care_ood_arc.csv"
OUT = "care_greedy_small.csv"
CHECKPOINT_EVERY = 10
MAX_CONSECUTIVE_FAILS = 5
PROBE_N = 20
FEATURE_COLS = ["lp_mean", "lp_min", "lp_first5_mean", "lp_ntokens",
                "small_prompt_tokens", "small_completion_tokens"]


def load_sources():
    frames = []
    for path, tag in ((MAIN, "main"), (ARC, "arc")):
        if not os.path.exists(path):
            continue
        d = pd.read_csv(path)
        if "small_decoding" in d.columns:                       # rows the collector already ran greedily
            d = d[d["small_decoding"] != "greedy"]
        d = d[d["large_answer"].notna() & (d["large_answer"].astype(str).str.strip() != "")]
        d = d[["query", "ground_truth", "format", "large_answer"]].copy()
        d["source"] = tag
        frames.append(d)
    return pd.concat(frames, ignore_index=True).drop_duplicates("query")


def determinism_probe(todo):
    sample = todo.head(PROBE_N)
    same, n = 0, 0
    for _, r in sample.iterrows():
        a1, _, _ = cc.call_small_model(r["query"])
        a2, _, _ = cc.call_small_model(r["query"])
        if a1 and a2:
            n += 1
            same += int(a1.strip() == a2.strip())
    rate = same / float(max(1, n))
    print("Determinism probe: %d/%d queries gave an identical answer twice (%.0f%%)" % (same, n, 100 * rate))
    if rate < 0.9:
        print("WARNING: greedy decoding is not fully stable on this machine/Ollama build "
              "(GPU non-determinism?). Labels will still be far more stable than sampling, but note it in the paper.")
    return rate


def main():
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    src = load_sources()
    done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
    done_q = set(done["query"]) if len(done) else set()
    todo = src[~src["query"].isin(done_q)]
    if limit:
        todo = todo.head(limit)

    print("=" * 70)
    print("CARE PHASE B -- deterministic (greedy) small-model pass, local only")
    print("=" * 70)
    if not cc.logprobs_supported():
        sys.exit("This Ollama build does not return token log-probs. Update Ollama and re-run.")
    print("%d rows to do (%d already done). About %.1f h.\n" % (len(todo), len(done_q), len(todo) * 5.0 / 3600.0))
    if not len(todo):
        return
    if "--skip-probe" not in sys.argv and not len(done_q):
        determinism_probe(todo)
        print("")

    rows, fails, consec = [], 0, 0

    def flush():
        if rows:
            cc.save_csv_atomic(pd.concat([done, pd.DataFrame(rows)], ignore_index=True), OUT)

    try:
        for i, (_, r) in enumerate(todo.iterrows()):
            if i % 10 == 0:
                print("[greedy %d/%d] %s" % (i + 1, len(todo), str(r["query"])[:70].replace("\n", " ")))
            ans, lat, feats = cc.call_small_model(r["query"])
            if not ans or not str(ans).strip():
                fails += 1
                consec += 1
                print("  ! empty small-model answer -> skipped (retried on next run)")
                if consec >= MAX_CONSECUTIVE_FAILS:
                    raise RuntimeError("5 consecutive empty answers -- is Ollama running? (`ollama list`)")
                continue
            consec = 0
            gt, fmt = str(r["ground_truth"]), r["format"]
            small_ok = bool(cc.score_answer(ans, gt, fmt))
            large_ok = bool(cc.score_answer(r["large_answer"], gt, fmt))
            row = {"query": r["query"], "source": r["source"], "small_answer_g": ans,
                   "small_correct_g": small_ok, "small_latency_g": lat, "large_correct_g": large_ok,
                   "label_g": int((not small_ok) and large_ok)}
            row.update({k: feats.get(k) for k in FEATURE_COLS})
            rows.append(row)
            if len(rows) % CHECKPOINT_EVERY == 0:
                flush()
    finally:
        flush()
    total = len(done_q) + len(rows)
    print("\nDone: %d new rows saved, %d failed (re-run to retry). %s has %d rows." % (len(rows), fails, OUT, total))
    left = len(src) - total
    if left > 0:
        print("%d rows still to do -- re-run this script." % left)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        sys.exit("\nSTOPPED: %s\nProgress is saved. Fix the problem and re-run." % e)
