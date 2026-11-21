"""
CARE — Abstention (Reject-Option) Mechanism: Real Evaluation
================================================================
Implements the two-threshold abstention band from Section V-D:
    prob < theta_low   -> route SMALL
    prob > theta_high  -> route LARGE
    otherwise (abstain) -> route LARGE (conservative default)

Sweeps the abstention band width on the VALIDATION set to produce the
real risk-coverage curve (paper Fig. 8 / Section IX-B), selects an
operating point, then reports real test-set numbers for:
    - the CARE row of Table II (accuracy, latency, cost reduction)
    - the ablation metrics of Table IV (incorrect downgrades,
      unnecessary escalations), using the real label_needs_large
      ground truth already computed during data collection

No new API calls -- reuses the trained model and existing results.

USAGE:
    python3 compute_abstention.py
"""
import json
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
center_threshold = clf_results["distilbert_calibrated"]["tuned_threshold"]
print(f"Using temperature T={temperature:.3f}, center threshold={center_threshold:.2f}\n")

train_df, val_df, test_df = split_frames(df, RANDOM_STATE)   # group-aware splits.csv if present (see make_splits.py)

tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_PATH)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

def get_probs(texts):
    encodings = tokenizer(list(texts), truncation=True, padding=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        logits = model(**encodings).logits
    return torch.softmax(logits / temperature, dim=1)[:, 1].numpy()

val_df = val_df.copy()
test_df = test_df.copy()
val_df["prob"] = get_probs(val_df["query"])
test_df["prob"] = get_probs(test_df["query"])


def route(probs, theta_low, theta_high):
    """Returns array of booleans: True = routed to large."""
    probs = np.array(probs)
    decision = np.zeros(len(probs), dtype=bool)
    decision[probs > theta_high] = True           # confidently large
    decision[(probs >= theta_low) & (probs <= theta_high)] = True   # abstain -> default large
    # probs < theta_low stays False (small)
    return decision


def evaluate(frame, theta_low, theta_high):
    routed_large = route(frame["prob"].values, theta_low, theta_high)
    correct = np.where(routed_large, frame["large_correct"], frame["small_correct"])
    accuracy = correct.mean()
    frac_large = routed_large.mean()
    latency = np.where(routed_large, frame["large_latency"], frame["small_latency"]).mean()
    return accuracy, frac_large, latency, routed_large


def incorrect_downgrade_rate(frame, routed_large):
    """Fraction of TRUE needs-large queries that got routed to small.
    This is the quantity Section V-D's abstention argument is actually about --
    distinct from overall accuracy."""
    true_needs_large = frame["label_needs_large"].values.astype(bool)
    if true_needs_large.sum() == 0:
        return float("nan")
    return float((~routed_large & true_needs_large).sum() / true_needs_large.sum())


# ---------------------------------------------------------------------
# RISK-COVERAGE SWEEP on VALIDATION set (real data, Fig. 8 / Sec. IX-B)
# ---------------------------------------------------------------------
print("=" * 70)
print("RISK-COVERAGE SWEEP (validation set, n=%d)" % len(val_df))
print("=" * 70)

band_widths = sorted(set(list(np.linspace(0.0, 0.6, 13)) + list(np.linspace(0.20, 0.30, 11))))
sweep_results = []
for w in band_widths:
    theta_low = max(0.0, center_threshold - w / 2)
    theta_high = min(1.0, center_threshold + w / 2)
    acc, frac_large, lat, routed_large_val = evaluate(val_df, theta_low, theta_high)
    down_rate = incorrect_downgrade_rate(val_df, routed_large_val)
    sweep_results.append({
        "band_width": round(float(w), 3), "theta_low": round(theta_low, 3), "theta_high": round(theta_high, 3),
        "val_accuracy": round(float(acc), 4), "val_fraction_routed_large": round(float(frac_large), 4),
        "val_mean_latency": round(float(lat), 3), "val_incorrect_downgrade_rate": round(down_rate, 4),
    })
    print(f"  width={w:.2f}  [{theta_low:.2f}, {theta_high:.2f}]  "
          f"val_acc={acc:.3f}  frac_large={frac_large:.3f}  latency={lat:.2f}s  downgrade_rate={down_rate:.3f}")

with open("risk_coverage_curve.json", "w") as f:
    json.dump(sweep_results, f, indent=2)
print("\nSaved full sweep to risk_coverage_curve.json (for Fig. 8)")

# Strategy A: maximize validation accuracy; break ties by lower cost (frac_large)
best_acc = max(sweep_results, key=lambda r: (r["val_accuracy"], -r["val_fraction_routed_large"]))
print(f"\n[Strategy A: max accuracy] band_width={best_acc['band_width']}, "
      f"theta=[{best_acc['theta_low']}, {best_acc['theta_high']}] "
      f"(val_acc={best_acc['val_accuracy']}, frac_large={best_acc['val_fraction_routed_large']}, "
      f"downgrade_rate={best_acc['val_incorrect_downgrade_rate']})")

# Strategy B: minimize incorrect-downgrade rate directly (the paper's actual Section V-D argument),
# subject to not increasing cost beyond what's needed -- break ties by lower frac_large
min_down = min(r["val_incorrect_downgrade_rate"] for r in sweep_results)
candidates_b = [r for r in sweep_results if r["val_incorrect_downgrade_rate"] == min_down]
best_down = min(candidates_b, key=lambda r: r["val_fraction_routed_large"])
print(f"[Strategy B: min incorrect-downgrade rate] band_width={best_down['band_width']}, "
      f"theta=[{best_down['theta_low']}, {best_down['theta_high']}] "
      f"(val_acc={best_down['val_accuracy']}, frac_large={best_down['val_fraction_routed_large']}, "
      f"downgrade_rate={best_down['val_incorrect_downgrade_rate']})")

# Strategy C: balanced -- minimize cost (frac_large) subject to keeping incorrect-downgrade
# rate at or below a small tolerance (3%), rather than driving it all the way to zero.
# This targets the "knee" of the risk-coverage curve.
TOLERANCE = 0.03
candidates_c = [r for r in sweep_results if r["val_incorrect_downgrade_rate"] <= TOLERANCE]
if candidates_c:
    best_balanced = min(candidates_c, key=lambda r: r["val_fraction_routed_large"])
    print(f"[Strategy C: balanced, downgrade<={TOLERANCE}] band_width={best_balanced['band_width']}, "
          f"theta=[{best_balanced['theta_low']}, {best_balanced['theta_high']}] "
          f"(val_acc={best_balanced['val_accuracy']}, frac_large={best_balanced['val_fraction_routed_large']}, "
          f"downgrade_rate={best_balanced['val_incorrect_downgrade_rate']})")
else:
    best_balanced = best_down
    print("[Strategy C] No candidate met tolerance; falling back to Strategy B.")

# Report all three strategies on the TEST set for direct comparison
print("\n--> Evaluating all three strategies on the test set:\n")
for label, point in [("A (cost-optimal)", best_acc), ("B (quality-optimal)", best_down), ("C (balanced)", best_balanced)]:
    tl, th = point["theta_low"], point["theta_high"]
    acc, frac, lat, routed = evaluate(test_df, tl, th)
    down = incorrect_downgrade_rate(test_df, routed)
    esc = (routed & ~test_df["label_needs_large"].values.astype(bool)).sum() / max((~test_df["label_needs_large"].values.astype(bool)).sum(), 1)
    cost_red = 1 - frac
    print(f"  Strategy {label}: accuracy={acc:.3f}, cost_reduction={cost_red:.3f}, "
          f"latency={lat:.2f}s, incorrect_downgrades={down:.3f}, unnecessary_escalations={esc:.3f}")

# Use Strategy C (balanced) as the headline CARE operating point for Table II/IV reporting below
theta_low_final, theta_high_final = best_balanced["theta_low"], best_balanced["theta_high"]
print(f"\n--> Using Strategy C (balanced) as the headline CARE operating point for the results below.")

# ---------------------------------------------------------------------
# REAL CARE ROW for Table II (test set)
# ---------------------------------------------------------------------
print("\n" + "=" * 70)
print(f"REAL CARE RESULT (test set, n={len(test_df)})")
print("=" * 70)

care_acc, care_frac_large, care_latency, routed_large = evaluate(test_df, theta_low_final, theta_high_final)
cost_reduction = 1 - care_frac_large

# Also recompute Static-Threshold (single threshold, no abstention) on test set for direct comparison
static_routed_large = test_df["prob"].values > center_threshold
static_correct = np.where(static_routed_large, test_df["large_correct"], test_df["small_correct"])
static_acc = static_correct.mean()
static_frac_large = static_routed_large.mean()

print(f"Static-Threshold (no abstention): accuracy={static_acc:.3f}, fraction_to_large={static_frac_large:.3f}")
print(f"CARE (with abstention):           accuracy={care_acc:.3f}, fraction_to_large={care_frac_large:.3f}, "
      f"latency={care_latency:.2f}s, cost_reduction_vs_always_large={cost_reduction:.3f}")

# ---------------------------------------------------------------------
# REAL TABLE IV METRICS: incorrect downgrades / unnecessary escalations
# Using the TRUE label_needs_large ground truth from data collection
# ---------------------------------------------------------------------
print("\n" + "=" * 70)
print("REAL ABLATION METRICS (Table IV) -- test set")
print("=" * 70)

true_needs_large = test_df["label_needs_large"].values.astype(bool)

def downgrade_escalation_rates(routed_large_arr):
    incorrect_downgrades = (~routed_large_arr & true_needs_large).sum() / max(true_needs_large.sum(), 1)
    unnecessary_escalations = (routed_large_arr & ~true_needs_large).sum() / max((~true_needs_large).sum(), 1)
    return incorrect_downgrades, unnecessary_escalations

static_down, static_esc = downgrade_escalation_rates(static_routed_large)
care_down, care_esc = downgrade_escalation_rates(routed_large)

print(f"Static-Threshold: incorrect_downgrades={static_down:.3f}, unnecessary_escalations={static_esc:.3f}")
print(f"CARE (abstention): incorrect_downgrades={care_down:.3f}, unnecessary_escalations={care_esc:.3f}")

summary = {
    "selected_operating_point": {"theta_low": theta_low_final, "theta_high": theta_high_final},
    "static_threshold": {
        "accuracy": round(float(static_acc), 4), "fraction_to_large": round(float(static_frac_large), 4),
        "incorrect_downgrades": round(float(static_down), 4), "unnecessary_escalations": round(float(static_esc), 4),
    },
    "care_with_abstention": {
        "accuracy": round(float(care_acc), 4), "fraction_to_large": round(float(care_frac_large), 4),
        "latency": round(float(care_latency), 3), "cost_reduction_vs_always_large": round(float(cost_reduction), 4),
        "incorrect_downgrades": round(float(care_down), 4), "unnecessary_escalations": round(float(care_esc), 4),
    },
}
with open("care_final_results.json", "w") as f:
    json.dump(summary, f, indent=2)
print("\nSaved to care_final_results.json")
