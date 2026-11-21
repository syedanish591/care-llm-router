"""
Repair care_full_results.csv: re-calls ONLY the large model (Groq) for rows
where large_answer is missing/empty. Leaves small_answer and all other
columns untouched -- avoids re-running the small model or re-downloading
MMLU/GSM8K.

Also prints the REAL exception on failure this time, so if it fails again
we'll know exactly why instead of guessing.

USAGE:
    export GROQ_API_KEY="your_verified_working_key"
    python3 repair_large_model_calls.py
"""
import os
import re
import time
import requests
import pandas as pd

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
CSV_PATH = "care_full_results.csv"
CHECKPOINT_EVERY = 10


def extract_number(text):
    text = text.replace(",", "")
    matches = re.findall(r"-?\d+\.?\d*", text)
    return matches[-1] if matches else None

def extract_letter(text):
    m = re.search(r"\b([ABCD])\b", text.upper())
    return m.group(1) if m else None

def score_answer(response_text, ground_truth, fmt):
    if not response_text or pd.isna(response_text):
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
        return extract_letter(response_text) == ground_truth
    else:
        return str(ground_truth).lower() in response_text.lower()


def call_large_model(prompt, retries=4):
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set.")
    last_error = None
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
            if resp.status_code != 200:
                last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                print(f"    ! API error: {last_error}")
                time.sleep(2 * (attempt + 1))
                continue
            content = resp.json()["choices"][0]["message"]["content"]
            return content, latency, None
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
            print(f"    ! Exception: {last_error}")
            time.sleep(2 * (attempt + 1))
    return "", None, last_error


def main():
    df = pd.read_csv(CSV_PATH)
    broken_mask = df["large_answer"].isna() | (df["large_answer"].astype(str).str.strip() == "")
    broken_idx = df[broken_mask].index.tolist()
    print(f"Found {len(broken_idx)} rows with missing large_answer out of {len(df)} total.\n")

    if not broken_idx:
        print("Nothing to repair.")
        return

    # quick live test before burning through all rows
    print("Running a quick live test call first...")
    test_ans, test_lat, test_err = call_large_model("What is 2+2?")
    if not test_ans:
        print(f"\n!! Test call failed: {test_err}")
        print("!! Fix the API key / connectivity issue before running this repair script.")
        return
    print(f"Test call succeeded: '{test_ans[:60]}' ({test_lat:.2f}s)\n")

    fixed = 0
    for i, idx in enumerate(broken_idx):
        row = df.loc[idx]
        q, gt, fmt = row["query"], row["ground_truth"], row["format"]
        print(f"[{i+1}/{len(broken_idx)}] ({row['tier']}) {str(q)[:55]}...")

        large_ans, large_lat, err = call_large_model(q)
        large_correct = score_answer(large_ans, gt, fmt)

        df.at[idx, "large_answer"] = large_ans
        df.at[idx, "large_correct"] = large_correct
        df.at[idx, "large_latency"] = large_lat
        df.at[idx, "label_needs_large"] = 1 if (not bool(row["small_correct"]) and large_correct) else 0

        if large_ans:
            fixed += 1

        if (i + 1) % CHECKPOINT_EVERY == 0:
            df.to_csv(CSV_PATH, index=False)
            print(f"  [checkpoint saved: {fixed}/{i+1} repaired so far]")

        time.sleep(1.0)

    df.to_csv(CSV_PATH, index=False)
    print(f"\nDone. Repaired {fixed}/{len(broken_idx)} rows.")
    print(f"\nLarge model overall accuracy now: {df['large_correct'].mean():.3f}")
    print(f"Label distribution: {int(df['label_needs_large'].sum())} positive / "
          f"{len(df) - int(df['label_needs_large'].sum())} negative")


if __name__ == "__main__":
    main()
