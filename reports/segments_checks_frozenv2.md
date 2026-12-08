# Segment checks - `frozenv2`

Train rows only (`v_train`); holdout not opened. Saved segment pipeline and model bundle read-only. Segments describe; the calibrated PD decides.

## Findings

- Segments with a real PD gap: none.
- Segments stable under both a new seed and an 80% sample (median Jaccard 0.75+): S6.
- 83% of S5 applicants are past due on paper but show 0 days once low-amount debts are ignored.

## 1. Calibrated PD inside each segment (out-of-fold predictions)

| Segment | n | Default rate | Mean cal. PD | Observed / expected | z | ROC-AUC (95% CI) |
|---|---|---|---|---|---|---|
| S1 | 12,682 | 5.89% | 5.87% | 1.00 | +0.11 | 0.810 (0.793-0.822) |
| S2 | 61,970 | 6.85% | 6.88% | 1.00 | -0.29 | 0.793 (0.786-0.798) |
| S3 | 48,549 | 7.71% | 7.65% | 1.01 | +0.50 | 0.783 (0.776-0.790) |
| S4 | 103,866 | 8.17% | 8.22% | 0.99 | -0.54 | 0.786 (0.781-0.790) |
| S5 | 770 | 15.71% | 14.59% | 1.08 | +0.98 | 0.782 (0.733-0.825) |
| S6 | 18,171 | 13.85% | 13.72% | 1.01 | +0.54 | 0.768 (0.759-0.777) |

With 6 segments tested, |z| above 2.64 is treated as a real gap (Bonferroni, 5%). The calibrator was fitted on these out-of-fold predictions, so the overall fit is optimistic; differences between segments are the point of this table.

## 2. Stability of the 6 segments

Adjusted Rand index against the saved labels (1 = identical, 0 = random):

| Refit | Median | Min | Max |
|---|---|---|---|
| new seed | 0.464 | 0.332 | 0.559 |
| 80% sample | 0.567 | 0.332 | 0.808 |

Best Jaccard overlap per segment (common reading: 0.75+ stable, below 0.6 not reliable):

| Refit | Segment | Median | Min |
|---|---|---|---|
| new seed | S1 | 0.15 | 0.14 |
| new seed | S2 | 0.51 | 0.39 |
| new seed | S3 | 0.45 | 0.43 |
| new seed | S4 | 0.47 | 0.43 |
| new seed | S5 | 0.27 | 0.04 |
| new seed | S6 | 0.78 | 0.72 |
| 80% sample | S1 | 0.15 | 0.10 |
| 80% sample | S2 | 0.82 | 0.39 |
| 80% sample | S3 | 0.91 | 0.45 |
| 80% sample | S4 | 0.48 | 0.45 |
| 80% sample | S5 | 0.27 | 0.04 |
| 80% sample | S6 | 0.79 | 0.73 |

Preprocessing was held fixed; 5 runs of each kind.

## 3. S5 past-due values

Train S5 applicants: 770. Median of each applicant's maximum POS days past due in the last 6 months: 2,046. Share with exactly one late contract: 91.0%.

Late monthly rows (last 6 months) by contract status:

| Status | Rows | Median SK_DPD | Median SK_DPD_DEF | Median future instalments |
|---|---|---|---|---|
| Active | 2919 | 1267.0 | 0.0 | 0.0 |
| Completed | 676 | 2611.5 | 0.0 | 0.0 |
| Demand | 168 | 3036.5 | 2443.5 | 0.0 |
| Amortized debt | 32 | 1838.5 | 1820.5 | 0.0 |

Applicants by severity (`SK_DPD_DEF` ignores low-amount debts):

| Group | n | Default rate |
|---|---|---|
| No past due in last 6 months | 2 | 0.00% |
| Past due, but 0 days after small-debt tolerance | 639 | 11.42% |
| 1-90 days after tolerance | 88 | 42.05% |
| Over 90 days after tolerance | 41 | 26.83% |
