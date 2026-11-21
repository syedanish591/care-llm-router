"""
care_phaseB_topk.py (v2) -- ONE coherent small-model run per row
================================================================
Re-runs the small model (greedy, local only, NO Groq key) on every row of care_greedy_small.csv and
saves, from THAT SINGLE GENERATION: the answer, latency, token counts, log-prob features and the
top-k confidence features. Labels are later graded from this saved answer, so every row's features
and label describe the same generation (the deployed system also runs the model once).

It also records whether the new answer equals the answer stored by the earlier greedy pass
(same_as_stored): that is the cross-session reproducibility of greedy decoding.

OUTPUT  care_greedy_run2.csv        resumable, Ctrl+C is safe
USAGE   python3 care_phaseB_topk.py [--limit N]        about 2-2.5 hours
"""
import os
import sys
import pandas as pd
import care_common as cc

SRC, OUT = "care_greedy_small.csv", "care_greedy_run2.csv"
FEATS = ["lp_mean", "lp_min", "lp_first5_mean", "lp_ntokens", "small_prompt_tokens", "small_completion_tokens",
         "first_margin", "first_entropy", "first_top1_prob", "mean_margin", "min_margin", "mean_entropy", "max_entropy"]


def main():
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    src = pd.read_csv(SRC)[["query", "small_answer_g"]].drop_duplicates("query")
    done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
    todo = src[~src["query"].isin(set(done["query"]) if len(done) else set())]
    if limit:
        todo = todo.head(limit)
    print("=" * 70)
    print("CARE PHASE B -- coherent small-model run (answer + all confidence features)")
    print("=" * 70)
    print("%d rows to do (%d already done). About %.1f h.\n" % (len(todo), len(done), len(todo) * 5.0 / 3600.0))
    if not cc.logprobs_supported():
        sys.exit("This Ollama build does not return token log-probs.")
    rows, consec, same = [], 0, 0

    def flush():
        if rows:
            cc.save_csv_atomic(pd.concat([done, pd.DataFrame(rows)], ignore_index=True), OUT)

    try:
        for i, (_, r) in enumerate(todo.iterrows()):
            if i % 10 == 0:
                print("[run2 %d/%d] %s" % (i + 1, len(todo), str(r["query"])[:70].replace("\n", " ")))
            ans, lat, ex = cc.call_small_model(r["query"])
            if not ans or not str(ans).strip() or "first_margin" not in ex:
                consec += 1
                print("  ! no answer / no top-k data -> skipped (retried on next run)")
                if consec >= 5:
                    raise RuntimeError("5 consecutive failures -- is Ollama running?")
                continue
            consec = 0
            ok = int(str(ans).strip() == str(r["small_answer_g"]).strip())
            same += ok
            row = {"query": r["query"], "small_answer_t": ans, "small_latency_t": lat, "same_as_stored": ok}
            row.update({k: ex.get(k) for k in FEATS})
            rows.append(row)
            if len(rows) % 10 == 0:
                flush()
    finally:
        flush()
    print("\nDone: %d rows saved; %d of them reproduced the earlier stored answer exactly." % (len(rows), same))


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        sys.exit("\nSTOPPED: %s\nProgress is saved. Fix the problem and re-run." % e)
