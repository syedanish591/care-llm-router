"""
CARE — Out-of-Distribution (Natural Query) Evaluation
=========================================================
Tests the trained classifier on 25 independently hand-authored queries,
phrased conversationally rather than in MMLU/GSM8K benchmark style.
This directly measures distribution shift (Section X / Section XI).

Needs ~25 real small+large model calls (quick). No dependency on
Phase 1 data beyond the trained classifier.

USAGE:
    export GROQ_API_KEY="your_verified_key"
    python3 compute_ood.py
"""
import os
import re
import json
import time
import requests
import numpy as np
import pandas as pd
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "phi3:mini"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
MODEL_PATH = "./distilbert_router_final"

# 25 independently authored, conversationally phrased queries -- NOT derived
# from MMLU/GSM8K/the factual list used in Phase 1. Mix of easy/medium/hard.
OOD_QUERIES = [
    ("hey quick one, what's 47 plus 68?", "115", "numeric"),
    ("can you tell me how many planets are in our solar system", "8", "substring"),
    ("if a train leaves at 60mph and travels for 3.5 hours, how far does it go", "210", "numeric"),
    ("whats the deal with photosynthesis, like what does it actually produce", "oxygen", "substring"),
    ("my friend has 3 times as many apples as me, i have 14, how many does she have", "42", "numeric"),
    ("who's the guy that came up with the theory of relativity", "einstein", "substring"),
    ("if i buy 4 shirts at 23 dollars each and a 15% discount, whats the total", "78.2", "numeric"),
    ("quick geography q -- whats the longest river on earth", "nile", "substring"),
    ("a recipe needs 2.5 cups of flour for 10 cookies, how much for 25 cookies", "6.25", "numeric"),
    ("whats the capital city of australia (not sydney, i know its a trick)", "canberra", "substring"),
    ("if a car depreciates 12% per year from 20000, whats it worth after 2 years", "15488", "numeric"),
    ("how many bones does a shark have (trick question maybe?)", "0", "substring"),
    ("a store marks up a 40 dollar item by 25% then discounts 10%, final price?", "45", "numeric"),
    ("whats the smallest country in the world by area", "vatican", "substring"),
    ("if 3 workers paint a fence in 8 hours, how long for 1 worker alone", "24", "numeric"),
    ("who wrote the original harry potter books", "rowling", "substring"),
    ("a tank fills at 5 liters/min and drains at 2 liters/min, time to fill 90L", "30", "numeric"),
    ("whats the chemical formula for table salt", "nacl", "substring"),
    ("if a movie is 2h15m and starts at 7:40pm what time does it end", "9:55", "substring"),
    ("how many time zones does russia span", "11", "substring"),
    ("a ladder 10ft leans against a wall, base is 6ft from wall, how high up the wall", "8", "numeric"),
    ("whats the tallest animal in the world", "giraffe", "substring"),
    ("if you invest 1000 at 5% simple interest for 3 years, total amount", "1150", "numeric"),
    ("who painted the mona lisa", "da vinci", "substring"),
    ("a pizza is cut into 8 slices, 3 people share equally, slices each (round down)", "2", "numeric"),
]

def call_small_model(prompt):
    try:
        t0 = time.time()
        resp = requests.post(OLLAMA_URL, json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False}, timeout=120)
        latency = time.time() - t0
        resp.raise_for_status()
        return resp.json()["response"], latency
    except Exception as e:
        print(f"  ! small model error: {e}")
        return "", None

def call_large_model(prompt, retries=3):
    for attempt in range(retries):
        try:
            t0 = time.time()
            resp = requests.post(GROQ_URL,
                headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
                json={"model": GROQ_MODEL, "messages": [{"role": "user", "content": prompt}]}, timeout=60)
            latency = time.time() - t0
            if resp.status_code == 429:
                time.sleep(5 * (attempt + 1)); continue
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"], latency
        except Exception as e:
            if attempt == retries - 1:
                print(f"  ! large model error: {e}")
                return "", None
            time.sleep(2 * (attempt + 1))
    return "", None

def extract_number(text):
    text = text.replace(",", "")
    matches = re.findall(r"-?\d+\.?\d*", text)
    return matches[-1] if matches else None

def score_answer(response_text, ground_truth, fmt):
    if not response_text:
        return False
    if fmt == "numeric":
        extracted = extract_number(response_text)
        if extracted is None:
            return False
        try:
            return abs(float(extracted) - float(ground_truth)) < 0.5  # slightly loose for rounding
        except ValueError:
            return False
    else:
        return str(ground_truth).lower() in response_text.lower()


def main():
    print("Collecting OOD results (real model calls)...\n")
    rows = []
    for i, (q, gt, fmt) in enumerate(OOD_QUERIES):
        print(f"[{i+1}/{len(OOD_QUERIES)}] {q[:55]}...")
        small_ans, small_lat = call_small_model(q)
        small_correct = score_answer(small_ans, gt, fmt)
        large_ans, large_lat = call_large_model(q)
        large_correct = score_answer(large_ans, gt, fmt)
        label = 1 if (not small_correct and large_correct) else 0
        rows.append({"query": q, "ground_truth": gt, "format": fmt,
                      "small_answer": small_ans, "small_correct": small_correct, "small_latency": small_lat,
                      "large_answer": large_ans, "large_correct": large_correct, "large_latency": large_lat,
                      "label_needs_large": label})
        time.sleep(1.0)

    ood_df = pd.DataFrame(rows)
    ood_df.to_csv("care_ood_results.csv", index=False)
    print(f"\nSaved {len(ood_df)} OOD rows to care_ood_results.csv")
    print(f"Label distribution: {ood_df['label_needs_large'].sum()} positive / {len(ood_df)-ood_df['label_needs_large'].sum()} negative")

    # --- Evaluate the trained classifier on this OOD set ---
    with open("classifier_results.json") as f:
        clf_results = json.load(f)
    temperature = clf_results["temperature"]
    threshold = clf_results["distilbert_calibrated"]["tuned_threshold"]

    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_PATH)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()

    encodings = tokenizer(list(ood_df["query"]), truncation=True, padding=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        logits = model(**encodings).logits
    probs = torch.softmax(logits / temperature, dim=1)[:, 1].numpy()

    routed_large = probs > threshold
    correct = np.where(routed_large, ood_df["large_correct"], ood_df["small_correct"])
    ood_acc = correct.mean()

    from sklearn.metrics import roc_auc_score
    try:
        ood_auc = roc_auc_score(ood_df["label_needs_large"], probs)
    except ValueError:
        ood_auc = float("nan")

    true_needs_large = ood_df["label_needs_large"].values.astype(bool)
    incorrect_downgrades = (~routed_large & true_needs_large).sum() / max(true_needs_large.sum(), 1)

    print("\n" + "=" * 70)
    print("OOD EVALUATION RESULTS (real, n=%d)" % len(ood_df))
    print("=" * 70)
    print(f"Router accuracy on OOD set: {ood_acc:.3f}")
    print(f"Router AUC on OOD set: {ood_auc:.3f}")
    print(f"Incorrect downgrade rate on OOD set: {incorrect_downgrades:.3f}")
    print(f"Fraction routed to large: {routed_large.mean():.3f}")

    with open("ood_results.json", "w") as f:
        json.dump({"ood_accuracy": round(float(ood_acc), 4), "ood_auc": round(float(ood_auc), 4),
                   "ood_incorrect_downgrades": round(float(incorrect_downgrades), 4),
                   "ood_fraction_large": round(float(routed_large.mean()), 4)}, f, indent=2)
    print("\nSaved to ood_results.json")

if __name__ == "__main__":
    main()
