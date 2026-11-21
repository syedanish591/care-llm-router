"""
care_phaseB_backfill.py -- give the ORIGINAL rows their small-model confidence features
=========================================================================================
Your first 990 rows were collected before we recorded token log-probs. This script
re-runs ONLY the small local model (Ollama / phi3:mini) on those rows. It needs
NO Groq key and uses NO Groq quota.

For every row without lp_mean in care_full_results.csv it records, from the NEW run:
    small_answer_bf, small_correct_bf, small_latency_bf, lp_mean, lp_min,
    lp_first5_mean, lp_ntokens, small_prompt_tokens, small_completion_tokens
and the training label recomputed from that SAME run:
    label_bf = (new small answer wrong) AND (stored large answer correct)
so features and label always come from one generation (no mismatch between the
answer the label describes and the log-probs the model sees).

The large-model answer is NOT re-called: it is already stored and is graded with
the fixed grader (care_common v2).

OUTPUT  care_backfill_small.csv   (a SEPARATE file keyed by `query`, so it can never
        collide with the collector that is appending to care_full_results.csv)

USAGE   python3 care_phaseB_backfill.py [--limit N]        resumable; Ctrl+C is safe
TIME    about 1.5-2 hours for 990 rows (local only)
"""

import os
import sys
import time
import pandas as pd

import care_common as cc

SRC = "care_full_results.csv"
OUT = "care_backfill_small.csv"
CHECKPOINT_EVERY = 10
MAX_CONSECUTIVE_FAILS = 5

FEATURE_COLS = ["lp_mean", "lp_min", "lp_first5_mean", "lp_ntokens",
                "small_prompt_tokens", "small_completion_tokens"]


def main():
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    src = pd.read_csv(SRC)
    if "lp_mean" not in src.columns:
        src["lp_mean"] = float("nan")
    todo = src[src["lp_mean"].isna()].copy()
    todo = todo[todo["large_answer"].notna() & (todo["large_answer"].astype(str).str.strip() != "")]
    done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
    done_q = set(done["query"]) if len(done) else set()
    todo = todo[~todo["query"].isin(done_q)]
    if limit:
        todo = todo.head(limit)

    print("=" * 70)
    print("CARE PHASE B -- small-model log-prob backfill (local only, no Groq)")
    print("=" * 70)
    if not cc.logprobs_supported():
        sys.exit("This Ollama build does not return token log-probs. Update Ollama and re-run.")
    print("%d rows need backfilling (%d already done). About %.1f h.\n"
          % (len(todo), len(done_q), len(todo) * 5.5 / 3600.0))

    rows, fails, consec = [], 0, 0

    def flush():
        if rows:
            cc.save_csv_atomic(pd.concat([done, pd.DataFrame(rows)], ignore_index=True), OUT)

    try:
        for i, (_, r) in enumerate(todo.iterrows()):
            if i % 10 == 0:
                print("[backfill %d/%d] %s" % (i + 1, len(todo), str(r["query"])[:70].replace("\n", " ")))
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
            row = {"query": r["query"], "small_answer_bf": ans, "small_correct_bf": small_ok,
                   "small_latency_bf": lat, "large_correct_bf": large_ok,
                   "label_bf": int((not small_ok) and large_ok)}
            row.update({k: feats.get(k) for k in FEATURE_COLS})
            rows.append(row)
            if len(rows) % CHECKPOINT_EVERY == 0:
                flush()
    finally:
        flush()
    total = len(done_q) + len(rows)
    print("\nDone: %d new rows saved, %d failed (re-run to retry). %s has %d rows." % (len(rows), fails, OUT, total))
    left = int(src["lp_mean"].isna().sum()) - total
    if left > 0:
        print("%d rows still to backfill -- re-run this script." % max(left, 0))


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        sys.exit("\nSTOPPED: %s\nProgress is saved. Fix the problem and re-run." % e)
