"""
audit_labels.py -- re-grade the dataset with the FIXED grader and measure label noise
=====================================================================================
Reads care_full_results.csv (never modifies it) and writes:
  care_full_results_regraded.csv   same rows, correct/label columns re-computed,
                                   old values kept in *_old columns
  audit_sample.csv                 ~50 rows for you to hand-check (fill the last column)

Needs no API calls and no Ollama -- it re-grades the answers already stored.

USAGE:  python3 audit_labels.py [input.csv]
"""
import sys
import pandas as pd
from care_common import (old_score_answer, score_answer, parse_answer)

SRC = sys.argv[1] if len(sys.argv) > 1 else "care_full_results.csv"
OUT = "care_full_results_regraded.csv"
SAMPLE = "audit_sample.csv"


def main():
    df = pd.read_csv(SRC)
    for c in ("small_answer", "large_answer"):
        df[c] = df[c].fillna("").astype(str)
    df["ground_truth"] = df["ground_truth"].astype(str)
    print("Loaded %d rows from %s\n" % (len(df), SRC))

    df["small_correct_old"] = df["small_correct"].astype(bool)
    df["large_correct_old"] = df["large_correct"].astype(bool)
    df["label_old"] = df["label_needs_large"].astype(int)

    df["small_correct"] = [score_answer(a, g, f) for a, g, f in zip(df.small_answer, df.ground_truth, df.format)]
    df["large_correct"] = [score_answer(a, g, f) for a, g, f in zip(df.large_answer, df.ground_truth, df.format)]
    df["label_needs_large"] = ((~df.small_correct) & df.large_correct).astype(int)

    # sanity: does the OLD grader reproduce the stored columns? (if not, stored data came from a different version)
    re_old_small = [old_score_answer(a, g, f) for a, g, f in zip(df.small_answer, df.ground_truth, df.format)]
    repro = (pd.Series(re_old_small) == df.small_correct_old.reset_index(drop=True)).mean()
    print("Old grader reproduces stored small_correct on %.1f%% of rows (sanity check)\n" % (100 * repro))

    print("=" * 64)
    print("EFFECT OF THE GRADER FIX")
    print("=" * 64)
    for col in ("small_correct", "large_correct", "label_needs_large"):
        old = df[col + "_old"] if col != "label_needs_large" else df["label_old"]
        changed = (df[col].astype(int) != old.astype(int))
        print("%-18s changed on %4d rows (%.1f%%)" % (col, changed.sum(), 100 * changed.mean()))
    print("\nLabel positives: old %d (%.1f%%)  ->  new %d (%.1f%%)" % (
        df.label_old.sum(), 100 * df.label_old.mean(),
        df.label_needs_large.sum(), 100 * df.label_needs_large.mean()))

    print("\nPer-tier accuracy (old -> new):")
    g = df.groupby("tier")
    for tier, sub in g:
        print("  %-26s n=%4d  small %.3f -> %.3f   large %.3f -> %.3f   label+ %.3f -> %.3f" % (
            tier, len(sub), sub.small_correct_old.mean(), sub.small_correct.mean(),
            sub.large_correct_old.mean(), sub.large_correct.mean(),
            sub.label_old.mean(), sub.label_needs_large.mean()))

    print("\nUnparseable answers (grader found no answer to extract):")
    for who in ("small", "large"):
        col = df[who + "_answer"]
        fail = [(f in ("numeric", "mc_letter")) and parse_answer(a, f) is None
                for a, f in zip(col, df.format)]
        empty = (col.str.strip() == "")
        df[who + "_unparsed"] = fail
        print("  %-5s empty=%4d  unparseable=%4d  (of %d)" % (who, empty.sum(), sum(fail), len(df)))
    print("  -> rows where the LARGE answer is empty/unparseable can wrongly look like"
          " 'large is wrong', which shrinks the positive class. Check these first.")

    df.to_csv(OUT, index=False)
    print("\nSaved %s" % OUT)

    # hand-audit sample: all disagreements (up to 25) + random rows (up to 25)
    changed = df[df.label_needs_large != df.label_old]
    a = changed.sample(min(25, len(changed)), random_state=1) if len(changed) else changed
    rest = df.drop(a.index)
    b = rest.sample(min(50 - len(a), len(rest)), random_state=1)
    s = pd.concat([a, b])[["tier", "format", "ground_truth", "query", "small_answer", "large_answer",
                           "label_old", "label_needs_large"]].copy()
    s["query"] = s["query"].str.slice(0, 300)
    s["small_answer"] = s["small_answer"].str.slice(0, 400)
    s["large_answer"] = s["large_answer"].str.slice(0, 400)
    s = s.rename(columns={"label_needs_large": "label_new"})
    s["grader_correct_yn"] = ""
    s.to_csv(SAMPLE, index=False)
    print("Saved %s  (%d rows). Open it and fill the last column: does label_new match what a human"
          " would conclude from the two answers? (y/n)" % (SAMPLE, len(s)))


if __name__ == "__main__":
    main()
