"""
make_splits.py -- leakage-safe train/val/test split
===================================================
  * GROUP-aware: a paraphrase always lands in the same split as its source query
    (otherwise the router is tested on a rewording of something it trained on).
  * Stratified by (tier, label) so every split has the same difficulty mix.
  * Exact-duplicate queries are dropped.
  * Held-out OOD data (care_ood_arc.csv) is never read here, so it can never leak.
  * Fixed seed; writes splits.csv (query, group, split). All later scripts
    (training, baselines, abstention, cascade) must load splits.csv instead of
    re-splitting on their own.

USAGE:  python3 make_splits.py [input.csv]     (default: care_full_results_regraded.csv)
"""
import sys
import random
import pandas as pd

SRC = sys.argv[1] if len(sys.argv) > 1 else "care_full_results_regraded.csv"
OUT = "splits.csv"
SEED = 42
FRACS = (("train", 0.70), ("val", 0.15), ("test", 0.15))


def main():
    df = pd.read_csv(SRC)
    n0 = len(df)
    df = df.drop_duplicates(subset="query", keep="first").reset_index(drop=True)
    print("Loaded %d rows (%d after dropping exact duplicate queries)" % (n0, len(df)))

    if "source_query" not in df.columns:
        df["source_query"] = None
    # A paraphrase with no recorded source (written by an older script) cannot be
    # grouped with its original, so it could leak into another split. Drop it.
    orphan = df["tier"].astype(str).str.endswith("_paraphrased") & df["source_query"].isna()
    if orphan.sum():
        print("WARNING: dropping %d paraphrase rows that have no source_query (cannot be grouped safely)." % orphan.sum())
        df = df[~orphan].reset_index(drop=True)
    df["group"] = df["source_query"].where(df["source_query"].notna(), df["query"])
    df["tier_base"] = df["tier"].astype(str).str.replace("_paraphrased", "", regex=False)

    # one stratum per group, taken from the group's source row (or its first row)
    first = df.sort_values("source_query", na_position="first").groupby("group", sort=False).head(1)
    strata = {}
    for _, r in first.iterrows():
        strata.setdefault((r["tier_base"], int(r["label_needs_large"])), []).append(r["group"])

    rng = random.Random(SEED)
    assign = {}
    for key in sorted(strata):
        groups = sorted(strata[key])
        rng.shuffle(groups)
        n = len(groups)
        n_val, n_test = int(round(n * FRACS[1][1])), int(round(n * FRACS[2][1]))
        for i, g in enumerate(groups):
            assign[g] = "test" if i < n_test else ("val" if i < n_test + n_val else "train")

    df["split"] = df["group"].map(assign)
    df[["query", "group", "split"]].to_csv(OUT, index=False)

    # ---- verification: no leakage ----
    split_of_group = df.groupby("group")["split"].nunique()
    assert (split_of_group == 1).all(), "a group spans multiple splits (leakage!)"
    assert df["query"].is_unique, "duplicate queries remain"
    print("Leakage checks passed: every group is in exactly one split; no duplicate queries.\n")

    print("%-6s %6s %9s" % ("split", "rows", "label+ %"))
    for s in ("train", "val", "test"):
        sub = df[df.split == s]
        print("%-6s %6d %8.1f%%" % (s, len(sub), 100 * sub.label_needs_large.mean()))
    print("\nRows per tier per split:")
    print(pd.crosstab(df.tier_base, df.split))
    print("\nSaved %s" % OUT)


if __name__ == "__main__":
    main()
