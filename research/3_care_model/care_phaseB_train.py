"""
care_phaseB_train.py -- Phase B: better signals, learning curve, held-out OOD test
===================================================================================
Inputs (same folder): care_full_results.csv, care_greedy_small.csv, care_ood_arc.csv
Label  : (greedy small answer wrong) AND (large answer correct), graded with the current grader

Feature sets (no tier / ground truth is ever used as a feature):
  query   : length, digits, operators, question words, TF-IDF -> SVD       (known BEFORE running any model)
  conf    : small-model token log-probs + answer length                    (needs the small model run first)
  both    : query + conf

Splits : group-aware 70/15/15 on the in-distribution rows (paraphrase stays with source),
         stratified by (tier, label). ARC-Challenge (OOD) is never used for training or tuning.
Outputs: phaseB_results.json, phaseB_unified.csv, phaseB_splits.csv
USAGE  : python3 care_phaseB_train.py
"""
import json
import os
import random
import re
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
CONF = ["lp_mean", "lp_min", "lp_first5_mean", "lp_ntokens", "small_completion_tokens", "ans_len"]


DISPUTED_PREFIXES = (   # GSM8K items whose official answer contradicts the question text (reviewed by hand)
    "Marin and his neighbor Nancy each eat 4 apples a day",
    "Cole wanted to buy new jeans for a dance contest",
    "In one hour, Ezra read twice as many books as Ahmed",
)


def build():
    """Re-grade every stored answer with the CURRENT grader (care_common v3), so labels never
    depend on the grader that was live when an answer was first collected."""
    import care_common as cc
    main = pd.read_csv("care_full_results.csv").drop_duplicates("query")
    arc = pd.read_csv("care_ood_arc.csv").drop_duplicates("query")
    g = pd.read_csv("care_greedy_small.csv").drop_duplicates("query")
    if os.path.exists("care_greedy_run2.csv"):
        # coherent run: answer + ALL confidence features from one generation; replaces the first greedy pass
        r2 = pd.read_csv("care_greedy_run2.csv").drop_duplicates("query")
        drop = [c for c in r2.columns if c not in ("query", "small_answer_t", "small_latency_t", "same_as_stored")]
        g = g[["query", "source", "label_g", "small_correct_g", "large_correct_g"]].merge(r2, on="query", how="inner")
        g = g.rename(columns={"small_answer_t": "small_answer_g", "small_latency_t": "small_latency_g"})
        print("Using care_greedy_run2.csv (coherent run): %d rows; %.0f%% reproduced the earlier answer." % (
            len(g), 100 * g.same_as_stored.mean()))
    keep = ["query", "tier", "format", "ground_truth", "large_answer", "source_query"]
    m = main[keep].merge(g.drop(columns=["source", "label_g", "small_correct_g", "large_correct_g"]), on="query", how="inner")
    a = arc[[c for c in keep if c in arc.columns]].merge(
        g[g.source == "arc"].drop(columns=["source", "label_g", "small_correct_g", "large_correct_g"]), on="query", how="inner")
    a["tier"], a["source_query"] = "ood_arc", np.nan
    m["ood"], a["ood"] = 0, 1
    df = pd.concat([m, a], ignore_index=True)
    df["small_ok"] = [bool(cc.score_answer(x, gt, f)) for x, gt, f in zip(df.small_answer_g, df.ground_truth.astype(str), df.format)]
    df["large_ok"] = [bool(cc.score_answer(x, gt, f)) for x, gt, f in zip(df.large_answer, df.ground_truth.astype(str), df.format)]
    df["label"] = ((~df.small_ok) & df.large_ok).astype(int)
    df["gt_disputed"] = df["query"].str.startswith(DISPUTED_PREFIXES)
    print("Dropping %d rows with disputed ground truth." % int(df.gt_disputed.sum()))
    df = df[~df.gt_disputed].reset_index(drop=True)
    df["ans_len"] = df["small_answer_g"].astype(str).str.len()
    for c in ("first_margin", "first_entropy", "first_top1_prob", "mean_margin", "min_margin", "mean_entropy", "max_entropy"):
        if c in df.columns and df[c].notna().mean() > 0.95 and c not in CONF:
            CONF.append(c)
    for c in CONF:
        if c not in df.columns:
            df[c] = np.nan
    return df


def make_splits(df):
    d = df[df.ood == 0].copy()
    d["group"] = d["source_query"].where(d["source_query"].notna(), d["query"])
    d["tier_base"] = d["tier"].astype(str).str.replace("_paraphrased", "", regex=False)
    first = d.sort_values("source_query", na_position="first").groupby("group", sort=False).head(1)
    strata = {}
    for _, r in first.iterrows():
        strata.setdefault((r["tier_base"], int(r["label"])), []).append(r["group"])
    rng, assign = random.Random(SEED), {}
    for key in sorted(strata):
        gs = sorted(strata[key])
        rng.shuffle(gs)
        n = len(gs)
        nv, nt = int(round(n * .15)), int(round(n * .15))
        for i, gname in enumerate(gs):
            assign[gname] = "test" if i < nt else ("val" if i < nt + nv else "train")
    d["split"] = d["group"].map(assign)
    assert (d.groupby("group")["split"].nunique() == 1).all(), "leakage"
    out = df.merge(d[["query", "group", "split"]], on="query", how="left")
    out.loc[out.ood == 1, "split"] = "ood"
    return out


def hand(q):
    q = str(q)
    return [len(q), len(q.split()), sum(c.isdigit() for c in q), len(re.findall(r"[+\-*/=^]", q)),
            int(bool(re.search(r"\bA\)", q))), q.count("\n"), int("?" in q),
            len(re.findall(r"\b(how many|what is|which|why|prove|find|calculate)\b", q.lower()))]


def featurize(df, tr_idx, which):
    """Fit text transforms on TRAIN rows only; return feature matrix for all rows."""
    parts = []
    if which in ("query", "both"):
        tf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        svd = TruncatedSVD(64, random_state=SEED)
        tf.fit(df.loc[tr_idx, "query"])
        svd.fit(tf.transform(df.loc[tr_idx, "query"]))
        parts.append(svd.transform(tf.transform(df["query"])))
        parts.append(np.array([hand(q) for q in df["query"]], dtype=float))
    if which in ("conf", "both"):
        parts.append(df[CONF].astype(float).fillna(0).values)
    return np.hstack(parts)


def models():
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)),
        "gbm": GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=SEED),
    }


def auc(y, p):
    return float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan")


def boot_ci(y, p, n=1000):
    rng = np.random.RandomState(SEED)
    y, p, v = np.asarray(y), np.asarray(p), []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        if len(set(y[i])) > 1:
            v.append(roc_auc_score(y[i], p[i]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main():
    df = make_splits(build())
    df.to_csv("phaseB_unified.csv", index=False)
    df[["query", "group", "split"]].to_csv("phaseB_splits.csv", index=False)
    print("Rows: %d  (%s)" % (len(df), df.split.value_counts().to_dict()))
    print("Positive rate by split:", df.groupby("split").label.mean().round(3).to_dict())
    tr = df.index[df.split == "train"]
    te = df.index[df.split == "test"]
    va = df.index[df.split == "val"]
    ood = df.index[df.split == "ood"]
    y = df["label"].values
    res = {"n": {k: int(v) for k, v in df.split.value_counts().items()}, "grid": {}, "learning_curve": {}}

    print("\n%-6s %-7s | %-8s %-8s %-8s %-9s %-9s" % ("feats", "model", "val", "test", "test_CI", "ARC-OOD", "test_AP"))
    best = None
    for which in ("query", "conf", "both"):
        X = featurize(df, tr, which)
        for name, mdl in models().items():
            mdl.fit(X[tr], y[tr])
            p = mdl.predict_proba(X)[:, 1]
            r = {"val": auc(y[va], p[va]), "test": auc(y[te], p[te]), "ood": auc(y[ood], p[ood]),
                 "test_ap": float(average_precision_score(y[te], p[te])), "test_ci": boot_ci(y[te], p[te])}
            res["grid"]["%s/%s" % (which, name)] = r
            print("%-6s %-7s | %-8.3f %-8.3f [%.2f,%.2f] %-9.3f %-9.3f" % (
                which, name, r["val"], r["test"], r["test_ci"][0], r["test_ci"][1], r["ood"], r["test_ap"]))
            if best is None or r["val"] > best[0]:
                best = (r["val"], which, name)
    print("\nBest by validation AUC: %s/%s (val %.3f)" % (best[1], best[2], best[0]))
    res["best_by_val"] = {"feats": best[1], "model": best[2], "val_auc": best[0]}

    # learning curve (best config): subsample TRAIN groups, 5 seeds
    print("\nLearning curve (%s/%s): test AUC vs training fraction" % (best[1], best[2]))
    groups = df.loc[tr, "group"].unique()
    for frac in (0.25, 0.5, 0.75, 1.0):
        vals, ovals = [], []
        for s in range(5):
            rng = np.random.RandomState(100 + s)
            keep = set(rng.choice(groups, int(len(groups) * frac), replace=False))
            sub = df.index[(df.split == "train") & df.group.isin(keep)]
            X = featurize(df, sub, best[1])
            mdl = models()[best[2]]
            if len(set(y[sub])) < 2:
                continue
            mdl.fit(X[sub], y[sub])
            p = mdl.predict_proba(X)[:, 1]
            vals.append(auc(y[te], p[te]))
            ovals.append(auc(y[ood], p[ood]))
        res["learning_curve"][str(frac)] = {"test_mean": float(np.mean(vals)), "test_sd": float(np.std(vals)),
                                           "ood_mean": float(np.mean(ovals)), "n_train": int(len(sub))}
        print("  %3d%% (n~%4d): test %.3f +/- %.3f | OOD %.3f" % (
            frac * 100, len(sub), np.mean(vals), np.std(vals), np.mean(ovals)))
    json.dump(res, open("phaseB_results.json", "w"), indent=2)
    print("\nSaved phaseB_results.json, phaseB_unified.csv, phaseB_splits.csv")


if __name__ == "__main__":
    main()
