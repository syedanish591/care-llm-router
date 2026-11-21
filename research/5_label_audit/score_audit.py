"""
score_audit.py -- read your hand-check of audit_sample.csv and report grader reliability.

In audit_sample.csv fill the LAST column (grader_correct_yn) with  Y  or  N  for every row:
  Y = label_new is right: a human reading the question, ground_truth and both answers would
      reach the same label  (label_new = 1 means "small model wrong AND large model right";
      0 means anything else)
  N = label_new is wrong
Leave a row blank if you cannot tell; blanks are ignored.

USAGE:  python3 score_audit.py
"""
import pandas as pd

d = pd.read_csv("audit_sample.csv")
col = d["grader_correct_yn"].astype(str).str.strip().str.upper()
done = col[col.isin(["Y", "N"])]
if not len(done):
    raise SystemExit("No Y/N entries found in the last column yet.")
n, bad = len(done), int((done == "N").sum())
agree = 1.0 - bad / float(n)
# 95% Wilson interval
z = 1.96
p = agree
centre = (p + z * z / (2 * n)) / (1 + z * z / n)
half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
print("Rows checked: %d of %d" % (n, len(d)))
print("Grader agrees with you on %d (%.0f%%); 95%% interval [%.0f%%, %.0f%%]" % (
    n - bad, 100 * agree, 100 * (centre - half), 100 * (centre + half)))
if bad:
    print("\nRows you marked N (look at these to find grader bugs):")
    bad_rows = d[col == "N"]
    for i, r in bad_rows.iterrows():
        print("  row %d | tier=%s | ground_truth=%s | label_new=%s" % (i + 2, r["tier"], r["ground_truth"], r["label_new"]))
