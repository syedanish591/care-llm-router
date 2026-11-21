"""
CARE — Real Table II Baseline Computation
=============================================
Uses the EXISTING care_full_results.csv (small/large correctness already
measured) and the ALREADY-TRAINED DistilBERT model to compute real
Always-Small, Always-Large, Random, and Static-Threshold numbers on the
actual held-out test split. No new API calls.

USAGE:
    python3 compute_baselines.py
"""
import json
import random
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

from care_common import default_csv, split_frames
CSV_PATH = default_csv("care_full_results.csv")
MODEL_PATH = "./distilbert_router_final"
RANDOM_STATE = 42

df = pd.read_csv(CSV_PATH)
with open("classifier_results.json") as f:
    clf_results = json.load(f)

temperature = clf_results["temperature"]
threshold = clf_results["distilbert_calibrated"]["tuned_threshold"]
print(f"Using temperature T={temperature:.3f}, decision threshold={threshold:.2f}\n")

# Recreate the EXACT same split used during training
train_df, val_df, test_df = split_frames(df, RANDOM_STATE)   # group-aware splits.csv if present (see make_splits.py)
print(f"Test set size: {len(test_df)}\n")

# --- Load trained classifier and get calibrated probabilities on test set ---
tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_PATH)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

encodings = tokenizer(list(test_df["query"]), truncation=True, padding=True, max_length=256, return_tensors="pt")
with torch.no_grad():
    logits = model(**encodings).logits
probs_cal = torch.softmax(logits / temperature, dim=1)[:, 1].numpy()

test_df = test_df.copy()
test_df["classifier_prob"] = probs_cal
test_df["routed_to_large"] = probs_cal > threshold

# ---------------------------------------------------------------------
# BASELINE 1: Always-Small
# ---------------------------------------------------------------------
always_small_acc = test_df["small_correct"].mean()
always_small_latency = test_df["small_latency"].mean()

# ---------------------------------------------------------------------
# BASELINE 2: Always-Large
# ---------------------------------------------------------------------
always_large_acc = test_df["large_correct"].mean()
always_large_latency = test_df["large_latency"].mean()

# ---------------------------------------------------------------------
# BASELINE 3: Random (averaged over many trials for a stable estimate)
# ---------------------------------------------------------------------
random.seed(1)
trials = 1000
random_accs, random_latencies = [], []
for _ in range(trials):
    decisions = [random.random() > 0.5 for _ in range(len(test_df))]
    acc = np.mean([
        test_df.iloc[i]["large_correct"] if decisions[i] else test_df.iloc[i]["small_correct"]
        for i in range(len(test_df))
    ])
    lat = np.mean([
        test_df.iloc[i]["large_latency"] if decisions[i] else test_df.iloc[i]["small_latency"]
        for i in range(len(test_df))
    ])
    random_accs.append(acc)
    random_latencies.append(lat)
random_acc = float(np.mean(random_accs))
random_latency = float(np.mean(random_latencies))

# ---------------------------------------------------------------------
# BASELINE 4: Static-Threshold (your trained, calibrated DistilBERT router)
# ---------------------------------------------------------------------
static_correct = [
    row["large_correct"] if row["routed_to_large"] else row["small_correct"]
    for _, row in test_df.iterrows()
]
static_acc = np.mean(static_correct)
static_latency = np.mean([
    row["large_latency"] if row["routed_to_large"] else row["small_latency"]
    for _, row in test_df.iterrows()
])
frac_routed_large = test_df["routed_to_large"].mean()
cost_reduction_vs_always_large = 1 - frac_routed_large

# ---------------------------------------------------------------------
# REPORT
# ---------------------------------------------------------------------
print("=" * 70)
print(f"REAL TABLE II BASELINE RESULTS (n = {len(test_df)} held-out test queries)")
print("=" * 70)
results = {
    "Always-Small":    {"accuracy": round(always_small_acc, 3), "mean_latency_s": round(always_small_latency, 2)},
    "Always-Large":    {"accuracy": round(always_large_acc, 3), "mean_latency_s": round(always_large_latency, 2)},
    "Random":          {"accuracy": round(random_acc, 3), "mean_latency_s": round(random_latency, 2)},
    "Static-Threshold (CARE classifier)": {
        "accuracy": round(static_acc, 3),
        "mean_latency_s": round(static_latency, 2),
        "fraction_routed_to_large": round(frac_routed_large, 3),
        "cost_reduction_vs_always_large": round(cost_reduction_vs_always_large, 3),
    },
}
print(json.dumps(results, indent=2))

with open("table2_baseline_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved to table2_baseline_results.json")

print("\nNOTE: Cascade (FrugalGPT-style) baseline is NOT included here -- not yet implemented.")
print("NOTE: Dollar-cost figures require per-query token counts, which were not logged during")
print("      data collection. Latency and accuracy above are exact; add token-based cost")
print("      tracking in a future run if exact $ figures are needed for the paper.")
