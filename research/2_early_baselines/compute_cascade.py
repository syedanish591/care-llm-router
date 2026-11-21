"""
CARE — Cascade (FrugalGPT-style) Baseline
=============================================
Simulates a cascade: always generate the small model's answer first, then
a lightweight VERIFIER (trained on query + small_answer) decides whether
to escalate to the large model. Unlike CARE's router, the verifier sees
the actual small-model answer, not just the query -- this is what makes
it a genuine cascade rather than a renamed router.

No new API calls: both small_answer and large_answer already exist in
care_full_results.csv from Phase 1 data collection.

USAGE:
    python3 compute_cascade.py
"""
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

from care_common import default_csv, split_frames
CSV_PATH = default_csv("care_full_results.csv")
RANDOM_STATE = 42

df = pd.read_csv(CSV_PATH)
df["verifier_text"] = df["query"].astype(str) + " [ANSWER] " + df["small_answer"].astype(str)
# verifier target: predict whether the small model's answer was WRONG (i.e., should escalate)
df["should_escalate"] = (~df["small_correct"].astype(bool)).astype(int)

train_df, val_df, test_df = split_frames(df, RANDOM_STATE)   # group-aware splits.csv if present (see make_splits.py)

print(f"Train/val/test sizes: {len(train_df)}/{len(val_df)}/{len(test_df)}\n")

# --- Train the verifier (TF-IDF on query+answer -> predict should_escalate) ---
vec = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
X_train = vec.fit_transform(train_df["verifier_text"])
X_val = vec.transform(val_df["verifier_text"])
X_test = vec.transform(test_df["verifier_text"])

clf = LogisticRegression(max_iter=1000, class_weight="balanced")
clf.fit(X_train, train_df["should_escalate"])

val_probs = clf.predict_proba(X_val)[:, 1]
test_probs = clf.predict_proba(X_test)[:, 1]

val_auc = roc_auc_score(val_df["should_escalate"], val_probs) if len(set(val_df["should_escalate"])) > 1 else float("nan")
print(f"Verifier AUC (predicting small-model correctness) on validation set: {val_auc:.3f}\n")

# --- Sweep escalation threshold on validation set ---
print("=" * 70)
print("CASCADE THRESHOLD SWEEP (validation set)")
print("=" * 70)
thresholds = np.linspace(0.1, 0.9, 17)
sweep = []
for t in thresholds:
    escalate = val_probs > t
    correct = np.where(escalate, val_df["large_correct"], val_df["small_correct"])
    acc = correct.mean()
    frac_escalated = escalate.mean()
    # cascade latency: ALWAYS pay small_latency, PLUS large_latency only if escalated (sequential)
    latency = val_df["small_latency"].values + np.where(escalate, val_df["large_latency"].values, 0)
    mean_latency = latency.mean()
    sweep.append({"threshold": round(float(t), 2), "val_accuracy": round(float(acc), 4),
                  "frac_escalated": round(float(frac_escalated), 4), "val_latency": round(float(mean_latency), 3)})
    print(f"  t={t:.2f}  acc={acc:.3f}  frac_escalated={frac_escalated:.3f}  latency={mean_latency:.2f}s")

# Select threshold maximizing accuracy, tie-break by lower escalation fraction (lower cost)
best = max(sweep, key=lambda r: (r["val_accuracy"], -r["frac_escalated"]))
t_final = best["threshold"]
print(f"\nSelected cascade threshold: {t_final} (val_acc={best['val_accuracy']}, frac_escalated={best['frac_escalated']})")

# --- Evaluate on test set ---
escalate_test = test_probs > t_final
cascade_correct = np.where(escalate_test, test_df["large_correct"], test_df["small_correct"])
cascade_acc = cascade_correct.mean()
frac_escalated_test = escalate_test.mean()
cascade_latency = (test_df["small_latency"].values + np.where(escalate_test, test_df["large_latency"].values, 0)).mean()
cost_reduction = 1 - frac_escalated_test  # fraction NOT escalated = avoided large-model cost

true_needs_large = test_df["label_needs_large"].values.astype(bool)
incorrect_downgrades = (~escalate_test & true_needs_large).sum() / max(true_needs_large.sum(), 1)
unnecessary_escalations = (escalate_test & ~true_needs_large).sum() / max((~true_needs_large).sum(), 1)

print("\n" + "=" * 70)
print(f"REAL CASCADE RESULT (test set, n={len(test_df)})")
print("=" * 70)
print(f"Accuracy: {cascade_acc:.3f}")
print(f"Fraction escalated to large: {frac_escalated_test:.3f}")
print(f"Cost reduction vs. Always-Large: {cost_reduction:.3f}")
print(f"Mean latency (sequential small+large on escalation): {cascade_latency:.2f}s")
print(f"Incorrect downgrades: {incorrect_downgrades:.3f}")
print(f"Unnecessary escalations: {unnecessary_escalations:.3f}")

results = {
    "verifier_val_auc": round(float(val_auc), 4),
    "selected_threshold": t_final,
    "test_accuracy": round(float(cascade_acc), 4),
    "test_fraction_escalated": round(float(frac_escalated_test), 4),
    "test_cost_reduction": round(float(cost_reduction), 4),
    "test_mean_latency": round(float(cascade_latency), 3),
    "test_incorrect_downgrades": round(float(incorrect_downgrades), 4),
    "test_unnecessary_escalations": round(float(unnecessary_escalations), 4),
}
with open("cascade_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved to cascade_results.json")
