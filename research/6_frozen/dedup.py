"""Step 3: deduplicate the pool against development data and within itself (Protocol rev 2, section 7). Reads only text.

    python3 research/6_frozen/dedup.py --choose-tau      development-only dry run: fixes tau by the pre-registered rule
    python3 research/6_frozen/dedup.py                   pool run with the fixed tau (pool/dedup_tau.json)

Normalisation: drop the MC template tail; MC = stem + the four option texts (newline-joined); NFKC; lowercase;
non-word characters -> space; collapse whitespace. Duplicates: identical normalised text (all strata); TF-IDF cosine >= tau
(MMLU and GSM8K families; vectoriser fitted once on development + pool texts sorted by SHA-256); arithmetic by canonical
form. Groups = connected components; any group with a development item is removed; otherwise the smallest SHA-256 member
is kept. Output: pool/pool_dedup.csv, pool/dedup_log.csv, pool/dedup_summary.json."""
import argparse
import json
import os
import re
import sys
import unicodedata

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import POOL_DIR, ROOT, register, text_sha  # noqa: E402
from care_router.features import MC_PAT  # noqa: E402
from build_pool import arith_canon  # noqa: E402

TAU_GRID = [round(0.05 * k, 2) for k in range(20, 5, -1)]      # 1.00, 0.95, ..., 0.30 (largest first)
# D-11 resolution: tau is family-specific ({"gsm": ..., "mc": ...}); see choose_tau.
MAX_REMOVAL = 0.05
BLOCK = 1000


def norm_text(prompt):
    t = str(prompt)
    m = MC_PAT.match(t)
    if m:
        t = "\n".join([m.group(1)] + [m.group(i) for i in (2, 3, 4, 5)])
    t = unicodedata.normalize("NFKC", t).lower()
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def family(stratum):
    if stratum in ("MMLU", "dev_MMLU", "dev_ARC"):
        return "mc"
    if stratum in ("GSM8K_train", "GSM8K_test_unused", "dev_GSM8K"):
        return "gsm"
    if stratum in ("Arithmetic", "dev_Arithmetic"):
        return "arith"
    return "other"


def dev_frame():
    d = pd.read_csv(os.path.join(ROOT, "data", "phaseB_unified_fmt.csv"))
    tier = {"medium_mmlu": "dev_MMLU", "hard_math": "dev_GSM8K", "hard_math_paraphrased": "dev_GSM8K", "ood_arc": "dev_ARC",
            "easy_arithmetic": "dev_Arithmetic", "easy_arithmetic_paraphrased": "dev_Arithmetic",
            "easy_factual": "dev_Factual", "easy_factual_paraphrased": "dev_Factual"}
    return pd.DataFrame({"prompt": d["query"], "stratum": d.tier.map(tier), "group": d["group"].fillna("ood").astype(str), "dev": True})


def similar_pairs(texts, tau):
    """All pairs (i < j) with TF-IDF cosine >= tau; texts already sorted by SHA-256."""
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, dtype=np.float64)
    X = v.fit_transform(texts)
    rows, cols, sims = [], [], []
    for s in range(0, X.shape[0], BLOCK):
        S = (X[s:s + BLOCK] @ X.T).toarray()
        for i in range(S.shape[0]):
            S[i, :s + i + 1] = -1                                  # keep j > i only
        r, c = np.where(S >= tau)
        rows.append(r + s); cols.append(c); sims.append(S[r, c])
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(sims)


def nn_similarity(texts):
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, dtype=np.float64)
    X = v.fit_transform(texts); out = np.zeros(X.shape[0])
    for s in range(0, X.shape[0], BLOCK):
        S = (X[s:s + BLOCK] @ X.T).toarray()
        S[np.arange(S.shape[0]), np.arange(s, s + S.shape[0])] = -1
        out[s:s + S.shape[0]] = S.max(1)
    return v, X, out


def choose_tau():
    """Development-only: the largest tau = 0.05k that still flags every development GSM8K paraphrase pair; stop if the
    implied removal share of development MMLU or GSM8K items exceeds 5%."""
    d = dev_frame()
    d["norm"] = d.prompt.map(norm_text); d["sha"] = d.norm.map(text_sha)
    rep = {"rule": "largest 0.05k flagging all development GSM8K paraphrase pairs; stop if removal share > 5%"}
    for fam in ("gsm", "mc"):
        x = d[d.stratum.map(family) == fam].sort_values("sha").reset_index(drop=True)
        v, X, nn = nn_similarity(x.norm.tolist())
        rep[fam] = {"n": int(len(x)), "share_with_neighbour_ge": {str(t): round(float((nn >= t).mean()), 4) for t in TAU_GRID}}
        if fam == "gsm":
            pairs = []
            for g, idx in x.groupby("group").groups.items():
                idx = list(idx)
                if len(idx) == 2:
                    pairs.append(float((X[idx[0]] @ X[idx[1]].T).toarray()[0, 0]))
            rep["gsm"]["paraphrase_pair_similarity"] = [round(p, 4) for p in pairs]
    pairs = rep["gsm"]["paraphrase_pair_similarity"]
    ok = [t for t in TAU_GRID if all(p >= t for p in pairs)]
    tau_single = max(ok) if ok else None
    rep["single_tau_rule"] = {"tau": tau_single, "removal_share": {f: rep[f]["share_with_neighbour_ge"][str(tau_single)] for f in ("gsm", "mc")}
                              if tau_single is not None else None, "outcome": "STOP (MMLU removal share above 5%)"}
    # D-11 resolution (21 Nov 2026, development data only, before freeze): one tau per family.
    #   GSM8K: the largest grid value that flags every development paraphrase pair (the pre-registered rule).
    #   MMLU:  no paraphrase pairs exist to anchor it, so the smallest grid value whose development removal share <= 5%.
    tau_gsm = tau_single
    tau_mc = min(t for t in TAU_GRID if rep["mc"]["share_with_neighbour_ge"][str(t)] <= MAX_REMOVAL)
    rep["tau"] = {"gsm": tau_gsm, "mc": tau_mc}
    ok_gsm = tau_gsm is not None and rep["gsm"]["share_with_neighbour_ge"][str(tau_gsm)] <= MAX_REMOVAL
    rep["status"] = "ok (family-specific tau, D-11 resolution)" if ok_gsm else "STOP: GSM8K tau not usable"
    json.dump(rep, open(os.path.join(POOL_DIR, "dedup_tau.json"), "w"), indent=1)
    register("dedup --choose-tau (development only)", "python3 research/6_frozen/dedup.py --choose-tau",
             outputs=[os.path.join(POOL_DIR, "dedup_tau.json")], note="tau=%s, %s" % (rep["tau"], rep["status"]))
    print(json.dumps(rep, indent=1))


def run_pool():
    tau_rep = json.load(open(os.path.join(POOL_DIR, "dedup_tau.json")))
    if not str(tau_rep.get("status", "")).startswith("ok"):
        sys.exit("REFUSED: tau not fixed (%s)" % tau_rep.get("status"))
    tau = tau_rep["tau"]
    pool = pd.read_csv(os.path.join(POOL_DIR, "pool_raw.csv")); pool["dev"] = False; pool["group"] = ""
    allr = pd.concat([dev_frame(), pool], ignore_index=True)
    allr["norm"] = allr.prompt.map(norm_text); allr["sha"] = allr.norm.map(text_sha)
    allr = allr.sort_values(["sha", "dev"], ascending=[True, False]).reset_index(drop=True)
    n = len(allr); er, ec, rule = [], [], []
    # exact duplicates (all strata)
    for _, idx in allr.groupby("sha").groups.items():
        idx = list(idx)
        for j in idx[1:]:
            er.append(idx[0]); ec.append(j); rule.append("exact")
    # arithmetic canonical form
    canon = allr.prompt.map(arith_canon)
    for _, idx in allr[canon.notna()].groupby(canon[canon.notna()]).groups.items():
        idx = list(idx)
        for j in idx[1:]:
            er.append(idx[0]); ec.append(j); rule.append("arith_canonical")
    # near duplicates within the MMLU and GSM8K families
    for fam in ("mc", "gsm"):
        sub = allr.index[allr.stratum.map(family) == fam].values
        r, c, _ = similar_pairs(allr.loc[sub, "norm"].tolist(), tau[fam])
        er += list(sub[r]); ec += list(sub[c]); rule += ["tfidf>=%.2f" % tau[fam]] * len(r)
    G = coo_matrix((np.ones(len(er)), (er, ec)), shape=(n, n))
    _, comp = connected_components(G, directed=False)
    allr["group_id"] = comp
    has_dev = allr.groupby("group_id").dev.any()
    allr["removed"] = ""
    allr.loc[(~allr.dev) & allr.group_id.map(has_dev), "removed"] = "group_with_development_item"
    cand = allr[(~allr.dev) & (allr.removed == "")]
    keep_idx = cand.sort_values("sha").groupby("group_id").head(1).index   # smallest SHA-256 member of each group
    rest = cand.index.difference(keep_idx)
    allr.loc[rest, "removed"] = "duplicate_within_pool"
    rule_of = {}
    for a, b, r_ in zip(er, ec, rule):
        rule_of.setdefault(b, r_); rule_of.setdefault(a, r_)
    allr["rule"] = [rule_of.get(i, "") for i in allr.index]
    pool_out = allr[(~allr.dev) & (allr.removed == "")].drop(columns=["dev", "group", "norm", "removed", "rule"])
    pool_out = pool_out.sort_values("sha").reset_index(drop=True)
    pool_out.to_csv(os.path.join(POOL_DIR, "pool_dedup.csv"), index=False)
    log = allr[(~allr.dev) & (allr.removed != "")][["qid", "stratum", "sha", "group_id", "removed", "rule"]]
    log.to_csv(os.path.join(POOL_DIR, "dedup_log.csv"), index=False)
    summ = {"tau": tau, "pool_before": pool.stratum.value_counts().to_dict(), "pool_after": pool_out.stratum.value_counts().to_dict(),
            "removed": log.groupby(["stratum", "removed"]).size().rename("n").reset_index().to_dict("records"),
            "removal_share": {s: round(1 - pool_out.stratum.value_counts().get(s, 0) / c, 4) for s, c in pool.stratum.value_counts().items()}}
    json.dump(summ, open(os.path.join(POOL_DIR, "dedup_summary.json"), "w"), indent=1, default=int)
    register("dedup (pool)", "python3 research/6_frozen/dedup.py", inputs=[os.path.join(POOL_DIR, "pool_raw.csv")],
             outputs=[os.path.join(POOL_DIR, x) for x in ("pool_dedup.csv", "dedup_log.csv", "dedup_summary.json")],
             note=json.dumps(summ["removal_share"]))
    print(json.dumps(summ, indent=1, default=int))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--choose-tau", action="store_true")
    a = ap.parse_args()
    choose_tau() if a.choose_tau else run_pool()
