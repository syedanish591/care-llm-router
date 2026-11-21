"""
CARE Phase 3 — Classifier Training & Calibration
===================================================
Trains and compares three routing-difficulty classifiers on the real
990-row Phase 1 dataset:
    (a) TF-IDF + Logistic Regression
    (b) Hand-engineered linguistic features + Logistic Regression
    (c) Fine-tuned DistilBERT (primary model), with temperature-scaling
        calibration applied afterward

Produces the real numbers for the paper's Table III (classifier ablation).

REQUIREMENTS:
    pip install scikit-learn pandas torch transformers --break-system-packages
    (torch install may take a few minutes; CPU-only is fine at this dataset size)

USAGE:
    python3 train_classifier.py
"""
import re
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

from care_common import default_csv, split_frames
CSV_PATH = default_csv("care_full_results.csv")
RANDOM_STATE = 42

# ---------------------------------------------------------------------
# 1. LOAD + SPLIT (70/15/15, stratified on label)
# ---------------------------------------------------------------------

df = pd.read_csv(CSV_PATH)
print(f"Loaded {len(df)} rows. Label distribution: "
      f"{int(df['label_needs_large'].sum())} positive / {len(df) - int(df['label_needs_large'].sum())} negative\n")

train_df, val_df, test_df = split_frames(df, RANDOM_STATE)   # group-aware splits.csv if present (see make_splits.py)
print(f"Split sizes -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}\n")

def metrics(y_true, y_prob, threshold=0.5):
    y_pred = (np.array(y_prob) > threshold).astype(int)
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else float("nan"),
    }

def expected_calibration_error(y_true, y_prob, n_bins=10):
    y_true, y_prob = np.array(y_true), np.array(y_prob)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if mask.sum() == 0:
            continue
        acc = y_true[mask].mean()
        conf = y_prob[mask].mean()
        ece += (mask.sum() / len(y_true)) * abs(acc - conf)
    return ece

results = {}

# ---------------------------------------------------------------------
# 2a. BASELINE 1: TF-IDF + Logistic Regression
# ---------------------------------------------------------------------
print("=" * 60)
print("Training Baseline 1: TF-IDF + Logistic Regression")
print("=" * 60)

vec = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
X_train_tfidf = vec.fit_transform(train_df["query"])
X_test_tfidf = vec.transform(test_df["query"])

clf_tfidf = LogisticRegression(max_iter=1000, class_weight="balanced")
clf_tfidf.fit(X_train_tfidf, train_df["label_needs_large"])
probs_tfidf = clf_tfidf.predict_proba(X_test_tfidf)[:, 1]

m = metrics(test_df["label_needs_large"], probs_tfidf)
m["ece"] = expected_calibration_error(test_df["label_needs_large"].values, probs_tfidf)
results["tfidf_logreg"] = m
print(json.dumps(m, indent=2))

# ---------------------------------------------------------------------
# 2b. BASELINE 2: Hand-engineered features + Logistic Regression
# ---------------------------------------------------------------------
print("\n" + "=" * 60)
print("Training Baseline 2: Hand-engineered features + Logistic Regression")
print("=" * 60)

REASONING_WORDS = ["calculate", "how many", "total", "percent", "average", "ratio", "remaining", "each"]

def extract_features(query):
    q = str(query)
    return [
        len(q),                                             # char length
        len(q.split()),                                      # word count
        len(re.findall(r"\d+", q)),                           # digit-token count
        sum(1 for w in REASONING_WORDS if w in q.lower()),    # reasoning-keyword count
        1 if "?" in q else 0,                                  # has question mark
        q.count("\n"),                                        # newlines (MMLU multi-choice formatting signal)
    ]

X_train_feat = np.array([extract_features(q) for q in train_df["query"]])
X_test_feat = np.array([extract_features(q) for q in test_df["query"]])

clf_feat = LogisticRegression(max_iter=1000, class_weight="balanced")
clf_feat.fit(X_train_feat, train_df["label_needs_large"])
probs_feat = clf_feat.predict_proba(X_test_feat)[:, 1]

m = metrics(test_df["label_needs_large"], probs_feat)
m["ece"] = expected_calibration_error(test_df["label_needs_large"].values, probs_feat)
results["handfeatures_logreg"] = m
print(json.dumps(m, indent=2))

# ---------------------------------------------------------------------
# 2c. PRIMARY MODEL: Fine-tuned DistilBERT
# ---------------------------------------------------------------------
print("\n" + "=" * 60)
print("Training Primary Model: Fine-tuned DistilBERT")
print("=" * 60)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset
    from transformers import (
        DistilBertTokenizerFast, DistilBertForSequenceClassification,
        Trainer, TrainingArguments
    )

    def best_threshold(y_true, y_prob):
        """Select the threshold on [0.05, 0.95] that maximizes F1 on the given set."""
        candidates = np.linspace(0.05, 0.95, 19)
        best_f1, best_t = -1, 0.5
        for t in candidates:
            pred = (np.array(y_prob) > t).astype(int)
            f1 = f1_score(y_true, pred, zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        return best_t, best_f1

    class WeightedTrainer(Trainer):
        """Trainer with class-weighted cross-entropy loss, matching the
        class_weight='balanced' setting already used in both baselines."""
        def __init__(self, *args, class_weights=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.class_weights = class_weights

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            loss_fct = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
            loss = loss_fct(logits, labels)
            return (loss, outputs) if return_outputs else loss

    class QueryDataset(Dataset):
        def __init__(self, texts, labels, tokenizer, max_len=256):
            self.encodings = tokenizer(list(texts), truncation=True, padding=True, max_length=max_len)
            self.labels = list(labels)
        def __len__(self):
            return len(self.labels)
        def __getitem__(self, idx):
            item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
            item["labels"] = torch.tensor(self.labels[idx])
            return item

    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
    model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

    train_ds = QueryDataset(train_df["query"], train_df["label_needs_large"], tokenizer)
    val_ds = QueryDataset(val_df["query"], val_df["label_needs_large"], tokenizer)
    test_ds = QueryDataset(test_df["query"], test_df["label_needs_large"], tokenizer)

    training_args = TrainingArguments(
        output_dir="./distilbert_router_checkpoints",
        num_train_epochs=4,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=10,
        learning_rate=2e-5,
        weight_decay=0.01,
        report_to=[],
    )

    n_pos = int(train_df["label_needs_large"].sum())
    n_neg = len(train_df) - n_pos
    class_weights = torch.tensor([len(train_df) / (2 * n_neg), len(train_df) / (2 * n_pos)], dtype=torch.float32)
    print(f"Class weights (neg, pos): {class_weights.tolist()}")

    trainer = WeightedTrainer(
        model=model, args=training_args, train_dataset=train_ds, eval_dataset=val_ds,
        class_weights=class_weights,
    )
    trainer.train()

    # Raw (uncalibrated) predictions on test set
    test_logits = trainer.predict(test_ds).predictions
    test_probs_raw = torch.softmax(torch.tensor(test_logits), dim=1)[:, 1].numpy()

    val_logits_raw = trainer.predict(val_ds).predictions
    val_probs_raw = torch.softmax(torch.tensor(val_logits_raw), dim=1)[:, 1].numpy()
    t_opt, val_f1_at_t = best_threshold(val_df["label_needs_large"].values, val_probs_raw)
    print(f"\nBest threshold selected on validation set: {t_opt:.2f} (val F1 = {val_f1_at_t:.3f})")

    m_raw = metrics(test_df["label_needs_large"], test_probs_raw, threshold=0.5)
    m_raw["ece"] = expected_calibration_error(test_df["label_needs_large"].values, test_probs_raw)
    m_raw_tuned = metrics(test_df["label_needs_large"], test_probs_raw, threshold=t_opt)
    m_raw["tuned_threshold"] = t_opt
    m_raw["precision_at_tuned_threshold"] = m_raw_tuned["precision"]
    m_raw["recall_at_tuned_threshold"] = m_raw_tuned["recall"]
    m_raw["f1_at_tuned_threshold"] = m_raw_tuned["f1"]
    results["distilbert_uncalibrated"] = m_raw
    print("\nDistilBERT (uncalibrated) -- @0.5 and @tuned threshold:")
    print(json.dumps(m_raw, indent=2))

    # --- Temperature scaling calibration, fit on validation set ---
    val_logits = trainer.predict(val_ds).predictions
    val_logits_t = torch.tensor(val_logits, dtype=torch.float32)
    val_labels_t = torch.tensor(val_df["label_needs_large"].values, dtype=torch.long)

    temperature = torch.nn.Parameter(torch.ones(1) * 1.5)
    optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=50)
    nll_loss = torch.nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        loss = nll_loss(val_logits_t / temperature, val_labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    T = temperature.item()
    print(f"\nFitted temperature: T = {T:.3f}")

    test_logits_t = torch.tensor(test_logits, dtype=torch.float32)
    test_probs_cal = torch.softmax(test_logits_t / T, dim=1)[:, 1].numpy()

    # temperature scaling preserves ranking, so the same threshold value
    # does not necessarily carry over numerically -- retune on calibrated val probs
    val_probs_cal = torch.softmax(val_logits_t / T, dim=1)[:, 1].numpy()
    t_opt_cal, val_f1_cal = best_threshold(val_df["label_needs_large"].values, val_probs_cal)

    m_cal = metrics(test_df["label_needs_large"], test_probs_cal, threshold=0.5)
    m_cal["ece"] = expected_calibration_error(test_df["label_needs_large"].values, test_probs_cal)
    m_cal_tuned = metrics(test_df["label_needs_large"], test_probs_cal, threshold=t_opt_cal)
    m_cal["tuned_threshold"] = t_opt_cal
    m_cal["precision_at_tuned_threshold"] = m_cal_tuned["precision"]
    m_cal["recall_at_tuned_threshold"] = m_cal_tuned["recall"]
    m_cal["f1_at_tuned_threshold"] = m_cal_tuned["f1"]
    results["distilbert_calibrated"] = m_cal
    results["temperature"] = T
    print("\nDistilBERT (calibrated) -- @0.5 and @tuned threshold:")
    print(json.dumps(m_cal, indent=2))

    model.save_pretrained("./distilbert_router_final")
    tokenizer.save_pretrained("./distilbert_router_final")
    print("\nModel saved to ./distilbert_router_final")

except ImportError as e:
    print(f"\n! torch/transformers not installed ({e}). Skipping DistilBERT training.")
    print("! Run: pip install torch transformers --break-system-packages")

# ---------------------------------------------------------------------
# 3. SAVE ALL RESULTS
# ---------------------------------------------------------------------
with open("classifier_results.json", "w") as f:
    json.dump(results, f, indent=2, default=str)

print("\n" + "=" * 60)
print("ALL RESULTS (-> classifier_results.json)")
print("=" * 60)
print(json.dumps(results, indent=2, default=str))
