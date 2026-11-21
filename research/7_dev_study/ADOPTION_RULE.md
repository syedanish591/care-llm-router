# Development study: pre-specified adoption rule (written 21 Nov 2026, before any variant was run)

Data: the 2,681 development questions only. 100 grouped splits (seed s = 0..99): 45% training / 35% calibration /
20% evaluation groups (`base.splits`, unchanged). Every variant is run on the same 100 splits.
Method: `care_router.pipeline` (v5b, delta_f = 0.05, B per operating point, n_eff, grid and start from training only).

Primary metric: mean pooled kept share on the evaluation part at alpha = 0.15, full mode.
A variant replaces the base design only if ALL hold:
1. kept share at alpha = 0.15 (full) improves by >= 1.0 point;
2. kept share at alpha = 0.10 and 0.20 (full) and at all three Fast targets does not drop by more than 1.0 point;
3. mean small-model passes per question rise by no more than 10%;
4. a variant that needs a new serving-time call (for example the RT verification prompt as a CARE feature) must improve
   the primary metric by >= 2.0 points, because it adds latency and new code to the served path.
Ties or failures keep the base design. Sensitivity runs (k, A_FRAC, B_RATE, delta) are reported, never adopted.
Evaluation-part violation rates are reported for transparency; they are single realisations and are not a selection criterion.
No fresh data exist when this rule is applied; fresh calibration and test data are never used for any choice.

## Combination rule (added 21 Nov 2026 after the first 4 of 23 round-1 variants had finished; nothing else was seen)
Round 1: every single variant against the base. Of the variants that pass the rule, adopt the one with the largest gain
on the primary metric. Round 2: the round-1 winner combined with each other round-1 passing variant, one at a time, each
judged against the round-1 winner by the same rule; adopt the best passing combination. Stop after round 2. Sensitivity
variants (knn*, afrac*, brate*, delta*) and n_planned / b_in_training (protocol checks) are never adopted.
