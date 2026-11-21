"""
CARE Phase 1 — Full-Scale Data Collection
===========================================
Collects ~900-1000 REAL queries across three difficulty tiers, runs each
through both models, and scores correctness. Resumable: if interrupted,
re-running will skip queries already completed.

Tiers:
    - easy:   generated arithmetic (unlimited, scored exactly) + hand-authored factual Qs
    - medium: REAL MMLU questions (57-subject multiple choice), via HuggingFace `datasets`
    - hard:   REAL GSM8K questions (multi-step math word problems), via GitHub

REQUIREMENTS:
    pip install requests pandas datasets --break-system-packages
    Ollama running locally with phi3:mini pulled
    GROQ_API_KEY exported

USAGE:
    export GROQ_API_KEY="your_key_here"
    python3 care_phase1_collection.py
    (safe to Ctrl+C and re-run later -- it resumes from care_full_results.csv)
"""

import os
import re
import json
import random
import time
import requests
import pandas as pd

random.seed(42)

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "phi3:mini"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

N_EASY_ARITHMETIC = 250
N_MMLU = 350
N_GSM8K = 350

OUTPUT_CSV = "care_full_results.csv"
CHECKPOINT_EVERY = 10

# ---------------------------------------------------------------------
# DATA COLLECTION
# ---------------------------------------------------------------------

def fetch_gsm8k(n):
    url = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
    print(f"Fetching GSM8K from GitHub ...")
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    lines = resp.text.strip().split("\n")
    random.shuffle(lines)
    items = []
    for line in lines[:n]:
        row = json.loads(line)
        question = row["question"]
        final_answer = row["answer"].split("####")[-1].strip().replace(",", "")
        items.append({"query": question, "ground_truth": final_answer, "tier": "hard_math", "format": "numeric"})
    print(f"  -> {len(items)} GSM8K questions loaded")
    return items


def fetch_mmlu(n):
    print("Fetching MMLU via HuggingFace `datasets` (this may take a minute on first run) ...")
    try:
        from datasets import load_dataset
    except ImportError:
        print("  ! `datasets` package not installed. Run: pip install datasets --break-system-packages")
        print("  ! Skipping MMLU for this run.")
        return []
    ds = load_dataset("cais/mmlu", "all", split="test")
    indices = list(range(len(ds)))
    random.shuffle(indices)
    items = []
    letters = ["A", "B", "C", "D"]
    for idx in indices[:n]:
        row = ds[idx]
        q = row["question"]
        choices = row["choices"]
        correct_idx = row["answer"]  # integer 0-3
        prompt = (
            f"{q}\n"
            f"A) {choices[0]}\nB) {choices[1]}\nC) {choices[2]}\nD) {choices[3]}\n"
            f"Answer with only the letter (A, B, C, or D)."
        )
        items.append({
            "query": prompt, "ground_truth": letters[correct_idx],
            "tier": "medium_mmlu", "format": "mc_letter"
        })
    print(f"  -> {len(items)} MMLU questions loaded")
    return items


def generate_arithmetic(n):
    items = []
    ops = ["+", "-", "*"]
    for _ in range(n):
        a = random.randint(2, 999)
        b = random.randint(2, 999)
        op = random.choice(ops)
        if op == "+":
            result = a + b
        elif op == "-":
            result = a - b
        else:
            a = random.randint(2, 99)
            b = random.randint(2, 99)
            result = a * b
        q = f"What is {a} {op} {b}?"
        items.append({"query": q, "ground_truth": str(result), "tier": "easy_arithmetic", "format": "numeric"})
    return items


FACTUAL_QUESTIONS = [
    ("What is the capital of France?", "paris"), ("What color is the sky on a clear day?", "blue"),
    ("How many days are in a week?", "7"), ("What is the largest planet in our solar system?", "jupiter"),
    ("Who wrote Romeo and Juliet?", "shakespeare"), ("What is the chemical symbol for water?", "h2o"),
    ("How many continents are there?", "7"), ("What is the opposite of hot?", "cold"),
    ("What language is primarily spoken in Brazil?", "portuguese"), ("How many legs does a spider have?", "8"),
    ("What is the capital of Japan?", "tokyo"), ("What planet do we live on?", "earth"),
    ("What is the currency used in the United States?", "dollar"), ("How many sides does a triangle have?", "3"),
    ("What is the capital of Italy?", "rome"), ("What gas do humans need to breathe to survive?", "oxygen"),
    ("What is the smallest prime number?", "2"), ("How many hours are in a day?", "24"),
    ("What is the capital of Germany?", "berlin"), ("What is the chemical symbol for gold?", "au"),
    ("How many months are in a year?", "12"), ("What is the tallest mountain in the world?", "everest"),
    ("What ocean is the largest?", "pacific"), ("What is the capital of Spain?", "madrid"),
    ("How many colors are in a rainbow?", "7"), ("What animal is known as the king of the jungle?", "lion"),
    ("What is the capital of Russia?", "moscow"), ("How many bones are in the adult human body?", "206"),
    ("What is the fastest land animal?", "cheetah"), ("What is the capital of Canada?", "ottawa"),
    ("What is the main gas in Earth's atmosphere?", "nitrogen"), ("What is the capital of Egypt?", "cairo"),
    ("What is the human body's largest organ?", "skin"), ("What is the capital of China?", "beijing"),
    ("How many teeth does an adult human typically have?", "32"), ("What is the capital of Australia?", "canberra"),
    ("What is the largest ocean animal?", "whale"), ("What is the capital of South Korea?", "seoul"),
    ("How many strings does a standard guitar have?", "6"), ("What is the capital of Mexico?", "mexico city"),
]

def get_factual():
    return [{"query": q, "ground_truth": a, "tier": "easy_factual", "format": "substring"} for q, a in FACTUAL_QUESTIONS]


# ---------------------------------------------------------------------
# MODEL CALLS with retry/backoff
# ---------------------------------------------------------------------

def call_small_model(prompt, retries=3):
    for attempt in range(retries):
        try:
            t0 = time.time()
            resp = requests.post(OLLAMA_URL, json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False}, timeout=120)
            latency = time.time() - t0
            resp.raise_for_status()
            return resp.json()["response"], latency
        except Exception as e:
            if attempt == retries - 1:
                return "", None
            time.sleep(2 * (attempt + 1))
    return "", None

def call_large_model(prompt, retries=4):
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY environment variable is not set.")
    for attempt in range(retries):
        try:
            t0 = time.time()
            resp = requests.post(GROQ_URL,
                headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
                json={"model": GROQ_MODEL, "messages": [{"role": "user", "content": prompt}]}, timeout=60)
            latency = time.time() - t0
            if resp.status_code == 429:
                wait = 5 * (attempt + 1)
                print(f"    (rate limited, waiting {wait}s...)")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            return content, latency
        except Exception as e:
            if attempt == retries - 1:
                return "", None
            time.sleep(3 * (attempt + 1))
    return "", None


# ---------------------------------------------------------------------
# SCORING
# ---------------------------------------------------------------------

def extract_number(text):
    text = text.replace(",", "")
    matches = re.findall(r"-?\d+\.?\d*", text)
    return matches[-1] if matches else None

def extract_letter(text):
    m = re.search(r"\b([ABCD])\b", text.upper())
    return m.group(1) if m else None

def score_answer(response_text, ground_truth, fmt):
    if not response_text:
        return False
    if fmt == "numeric":
        extracted = extract_number(response_text)
        if extracted is None:
            return False
        try:
            return abs(float(extracted) - float(ground_truth)) < 1e-6
        except ValueError:
            return False
    elif fmt == "mc_letter":
        extracted = extract_letter(response_text)
        return extracted == ground_truth
    else:  # substring
        return ground_truth.lower() in response_text.lower()


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main():
    print("=" * 70)
    print("CARE PHASE 1 -- FULL-SCALE DATA COLLECTION (resumable)")
    print("=" * 70)

    dataset = (
        generate_arithmetic(N_EASY_ARITHMETIC)
        + get_factual()
        + fetch_mmlu(N_MMLU)
        + fetch_gsm8k(N_GSM8K)
    )
    random.shuffle(dataset)
    print(f"\nTotal target dataset size: {len(dataset)} queries\n")

    # Resume support: load existing results, skip already-done queries
    done_queries = set()
    if os.path.exists(OUTPUT_CSV):
        existing = pd.read_csv(OUTPUT_CSV)
        done_queries = set(existing["query"].tolist())
        print(f"Found existing {OUTPUT_CSV} with {len(existing)} completed queries -- resuming.\n")
    else:
        existing = pd.DataFrame()

    new_rows = []
    remaining = [item for item in dataset if item["query"] not in done_queries]
    print(f"{len(remaining)} queries remaining to process.\n")

    for i, item in enumerate(remaining):
        q, gt, tier, fmt = item["query"], item["ground_truth"], item["tier"], item["format"]
        print(f"[{i+1}/{len(remaining)}] ({tier}) {q[:55]}...")

        small_ans, small_lat = call_small_model(q)
        small_correct = score_answer(small_ans, gt, fmt)

        large_ans, large_lat = call_large_model(q)
        large_correct = score_answer(large_ans, gt, fmt)

        label = 1 if (not small_correct and large_correct) else 0

        new_rows.append({
            "query": q, "tier": tier, "format": fmt, "ground_truth": gt,
            "small_answer": small_ans, "small_correct": small_correct, "small_latency": small_lat,
            "large_answer": large_ans, "large_correct": large_correct, "large_latency": large_lat,
            "label_needs_large": label
        })

        if (i + 1) % CHECKPOINT_EVERY == 0:
            combined = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
            combined.to_csv(OUTPUT_CSV, index=False)
            print(f"  [checkpoint saved: {len(combined)} total rows]")

        time.sleep(0.4)

    combined = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
    combined.to_csv(OUTPUT_CSV, index=False)
    print(f"\nDone. {len(combined)} total rows saved to {OUTPUT_CSV}")
    print("\nTier breakdown:")
    print(combined["tier"].value_counts())
    print(f"\nLabel distribution: {combined['label_needs_large'].sum()} positive / "
          f"{len(combined) - combined['label_needs_large'].sum()} negative")


if __name__ == "__main__":
    main()
