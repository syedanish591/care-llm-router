"""Development data for the study: the 2,681 in-distribution questions with every collected signal.
Adds: B (B1-B3 from the stored greedy answer), source benchmark, RT's raw confidence and transformed signal, lp baseline."""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from care_collect.paths import DATA_DIR  # noqa: E402
from care_router.pipeline import b_mask  # noqa: E402
from care_router.train import load  # noqa: E402

SOURCE = {"medium_mmlu": "MMLU", "hard_math": "GSM8K", "hard_math_paraphrased": "GSM8K", "easy_arithmetic": "Arithmetic",
          "easy_arithmetic_paraphrased": "Arithmetic", "easy_factual": "Factual", "easy_factual_paraphrased": "Factual"}


def rt_xi(p, mc):
    """Rational Tuning's transformed confidence (Zellinger & Thomson, TMLR 2025), as in exp_rt_compare.py."""
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.where(mc, np.log(1 / (1 - p)), np.where(p >= 0.5, np.log(1 / (1 - p)), -np.log(1 / p)))


def load_dev():
    ind = load(DATA_DIR)
    rt = pd.read_csv(os.path.join(DATA_DIR, "care_rtsignal.csv")).drop_duplicates("query")[["query", "rt_pY"]]
    os_ = pd.read_csv(os.path.join(DATA_DIR, "care_optscore.csv")).drop_duplicates("query")
    os_["rt_mc_conf"] = os_[["s0_pA", "s0_pB", "s0_pC", "s0_pD"]].max(axis=1)
    ind = ind.merge(rt, on="query", how="left").merge(os_[["query", "rt_mc_conf"]], on="query", how="left")
    mc = (ind.fmtk == "mc").values
    ind["rt_raw"] = np.where(mc, ind.rt_mc_conf, ind.rt_pY).astype(float)
    ind["rt_xi"] = rt_xi(ind.rt_raw.fillna(0.0).values, mc)
    P0 = os_[["query", "s0_pA", "s0_pB", "s0_pC", "s0_pD"]].copy()
    P0["mc_arg0"] = np.array(list("ABCD"))[P0[["s0_pA", "s0_pB", "s0_pC", "s0_pD"]].values.argmax(1)]
    ind = ind.merge(P0[["query", "mc_arg0"]], on="query", how="left")
    # label of the option-score answer (variant mc_os0): wrong iff the original-order letter-probability argmax != key
    ind["wrong_os0"] = np.where(mc, (ind.mc_arg0 != ind.ground_truth.astype(str)).astype(int), ind.wrong)
    ind["source"] = ind.tier.map(SOURCE)
    ind["B"] = b_mask(ind)
    assert ind["query"].is_unique and len(ind) == 2681, len(ind)
    return ind


def splits(ind, seed):
    """Unchanged development split (research/4_final_experiments/improvement_ideas/base.py): 45/35/20 by group."""
    rng = np.random.RandomState(seed); ug = rng.permutation(ind.gid.unique()); n = len(ug)
    a = set(ug[:int(.45 * n)]); b = set(ug[int(.45 * n):int(.80 * n)])
    return ind[ind.gid.isin(a)].copy(), ind[ind.gid.isin(b)].copy(), ind[~ind.gid.isin(a | b)].copy()


if __name__ == "__main__":
    d = load_dev()
    print(len(d), d.fmtk.value_counts().to_dict(), "B:", d.groupby("fmtk").B.sum().to_dict())
    print("rt_raw missing:", int(d.rt_raw.isna().sum()), "| sources:", d.source.value_counts().to_dict())
