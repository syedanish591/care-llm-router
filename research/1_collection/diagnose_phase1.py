"""
Diagnose why label_needs_large is 0 across all rows.
Run this against your existing care_full_results.csv -- no API calls made.

USAGE:
    python3 diagnose_phase1.py
"""
import pandas as pd

df = pd.read_csv("care_full_results.csv")
print(f"Total rows: {len(df)}\n")

print("=== Per-tier accuracy (small vs large) ===")
print(df.groupby("tier")[["small_correct", "large_correct"]].mean())

print("\n=== Empty/failed response counts ===")
print(f"Small model empty answers:  {(df['small_answer'].isna() | (df['small_answer'] == '')).sum()} / {len(df)}")
print(f"Large model empty answers:  {(df['large_answer'].isna() | (df['large_answer'] == '')).sum()} / {len(df)}")

print("\n=== Overall correctness ===")
print(f"Small model overall accuracy: {df['small_correct'].mean():.3f}")
print(f"Large model overall accuracy: {df['large_correct'].mean():.3f}")

print("\n=== Cases where small is correct but large is NOT (should be common, sanity check) ===")
mask = df["small_correct"] & ~df["large_correct"]
print(f"Count: {mask.sum()}")

print("\n=== Cases where large is correct but small is NOT (these should be your positive labels!) ===")
mask2 = ~df["small_correct"].astype(bool) & df["large_correct"].astype(bool)
print(f"Count: {mask2.sum()}")
if mask2.sum() == 0:
    print("--> Confirmed: this is exactly why label_needs_large is 0 everywhere.")
    print("--> Either large_correct is never True, or it's never True exactly where small_correct is False.")

print("\n=== Sample of 5 MMLU rows (query, small_answer, large_answer, ground_truth, both correct flags) ===")
mmlu_sample = df[df["tier"] == "medium_mmlu"].sample(min(5, len(df[df["tier"]=="medium_mmlu"])), random_state=1)
for _, row in mmlu_sample.iterrows():
    print(f"\nQ: {row['query'][:100]}...")
    print(f"  ground_truth: {row['ground_truth']}")
    print(f"  small_answer: {str(row['small_answer'])[:150]}")
    print(f"  small_correct: {row['small_correct']}")
    print(f"  large_answer: {str(row['large_answer'])[:150]}")
    print(f"  large_correct: {row['large_correct']}")

print("\n=== Sample of 5 hard_math rows ===")
math_sample = df[df["tier"] == "hard_math"].sample(min(5, len(df[df["tier"]=="hard_math"])), random_state=1)
for _, row in math_sample.iterrows():
    print(f"\nQ: {row['query'][:100]}...")
    print(f"  ground_truth: {row['ground_truth']}")
    print(f"  small_answer: {str(row['small_answer'])[:150]}")
    print(f"  small_correct: {row['small_correct']}")
    print(f"  large_answer: {str(row['large_answer'])[:150]}")
    print(f"  large_correct: {row['large_correct']}")
