# Handoff 02 -> 03 (cc 01, 04, 05): v2 aggregates in `data/processed_v2/`
Branch `agent/02-data`. Shared `data/processed/` and its `schema.json` were NOT touched. Switching any pointer to v2 is Agent 01's decision.

## What is there
- `data/processed_v2/application_train.parquet` (307,511 x 347) and `application_test.parquet` (48,744 x 346) = all 231 existing columns bit-identical
  (checked with `assert_frame_equal(check_exact=True)` inside the build, same order) + **116 new columns**. TARGET sum/rate unchanged, SK_ID_CURR unique, rows unchanged after every join.
- `new_columns.json` (group -> columns), `new_column_stats.json` (null %, PSI, SMD, dtype, description per column), `schema.json` (existing schema entries + `v2_new`, `v2_group`, `psi`, `description`),
  data dictionary `docs/data/data-dictionary-v2.md` (generated).
- **data_version `v2-4ca78ce5f83cb`** (sha256 over raw-file hashes + `aggregate_v2.py` hash + base data_sha256; base `3f3e26a7c9e1fee9`).
- Contract status: additive columns, **proposal only** - suggest Agent 01 add a "v2 (additive)" paragraph to `docs/contracts/data-contract.md` once adopted. Column names follow the group-prefix convention below (not `<source>_<col>_<stat>`) so groups can be ablated by prefix.

## Columns by group (null % = share of train rows with no observation; counts are 0, not NaN)
| group (prefix) | n | contents | null % train (median / max) | PSI max | PSI>=0.1 |
|---|---|---|---|---|---|
| `w_*` windows 3/6/12m | 57 | installments (late cnt/rate, late days mean/max, pay ratio, underpaid rate), POS (dpd cnt/rate/max/mean, dpd_def cnt), credit card (rows, utilisation, max util, dpd cnt, drawings, pay ratio vs minimum) | 32.7 / 89.6 | 0.027 | 0 |
| `trend_*` last 3m vs months 4-12 | 9 | installments late-rate diff/ratio, late-days diff, pay-ratio diff; POS dpd-rate diff/ratio, dpd-mean diff; card dpd-rate diff, util diff | 56.2 / 79.3 | 0.012 | 0 |
| `prevst_*` Approved vs Refused | 25 | counts, share, 1y counts, amounts (application/credit), annuity, CNT_PAYMENT, recency (days since last/first), credit-to-application, refused share 1y, last-decision-refused | 5.7 / 70.2 | 0.061 | 0 |
| `bureauac_*` Active vs Closed | 25 | count, credit/debt sum, utilisation, overdue sum/count/max days, max overdue amount, prolongations, annuity sum, recency, active limit sum; **no bureau_balance-derived column** | 29.4 / 80.1 | 0.980 | 2 |
Per-column null %, PSI (train deciles vs test; test used for diagnostics only) and descriptions: `docs/data/data-dictionary-v2.md`.
Windows: 3m = instalment due within 90 days / MONTHS_BALANCE >= -3; 6m = 180 / -6; 12m = 365 / -12. Only DAYS_* <= 0 and MONTHS_BALANCE <= 0 rows are read (SQL filter in each aggregator; verified: 0 future rows in raw files). Nothing reads TARGET.

## Warnings for 03/04 (drift, from A2/A3)
1. **`bureauac_active_annuity_sum`, `bureauac_closed_annuity_sum` (PSI 0.98/0.96; null train ~80% vs test 36-40%) are a data-regime proxy, not credit risk** - same issue as the existing `bureau_amt_annuity_sum/_mean` (PSI 1.23, currently in the model feature set). Recommend excluding them from model feature sets; analysis and robust-variant proposal: `docs/data/bureau-balance-shift-analysis.md`.
2. `prevst_*` coverage differs: customers with no previous_application are 5.35% in train vs 1.94% in test (NaN in all `prevst_*_share`, `*_approved_*`); PSI max 0.061, `prevst_approved_share` 0.050 and `prevst_approved_days_since_first` 0.061 are the highest. Probably benign but not zero.
3. Other new columns are stable: all `w_*`/`trend_*` PSI < 0.03; in the adversarial model they add only +0.003 AUC beyond the no-annuity base (`docs/data/adversarial-validation.md`). Train vs test AUC is 0.97 overall and 0.92 even without the 9 bureau_balance + annuity columns, so the population gap is broader than those columns (cause of the remainder not isolated).
4. Many columns are NaN for most customers (credit-card windows 75-90%, trend 50-79%). They are never imputed; tree models handle NaN. Do not zero-fill.

## Quality checks run (real runs)
- Row counts / key uniqueness / TARGET unchanged: asserted in `build_v2`, every aggregate checked for ids outside application (0 outside).
- Independent pandas recomputation on 2,000 random train customers: `w_inst_12m_cnt` and `w_inst_12m_late_cnt` max abs diff 0, `w_inst_12m_pay_ratio` 2e-15, `bureauac_active_debt_sum` 5e-10.
- Determinism: two full builds (threads=1) produce bit-identical parquet for train and test. Parallel DuckDB (threads=4) changes float SUMs in the last bits (~1e-16), therefore the default is `threads=1`.
- Tests: `tests/unit/test_data_v2.py` (8 tests: hand-computed values on synthetic CSVs incl. a future-dated row that must be dropped, key uniqueness, naming/collision, determinism of `attach_all`, real-data invariants on processed_v2 when built; skipped if absent). Full suite: **149 passed** (141 existing + 8 new), 134.7 s.

## How to rebuild
```
cd <worktree>; PYTHONUTF8=1 ..\..\Credit-risk\.venv\Scripts\python.exe -m src.data.build_v2      # reads data/raw + data/processed, writes data/processed_v2 (~2 min, threads=1, <3 GB RAM)
python -m src.data.dictionary_v2                       # regenerates docs/data/data-dictionary-v2.md
python -m src.data.bb_shift_analysis                   # A2 evidence (data/interim/*.json)
python -m src.data.adversarial && python -m src.data.adversarial_report   # A3 (~20 min with 4 threads on a busy laptop)
```
Options: `--threads N` (float sums then differ at ~1e-16), `--memory-limit 3GB`, `--out`. Runtime of the last build: 122 s (installments 34 s, POS 21 s, cards 19 s, previous 7 s, bureau 8 s plus parquet/PSI). Code: `src/data/aggregate_v2.py` (SQL per table), `build_v2.py`.

## Not run / open
- No model was trained on the v2 columns (not my role); no OOF/ablation numbers exist. Ablation by prefix (`w_`, `trend_`, `prevst_`, `bureauac_`) is for 03/04.
- bureau_balance columns remain excluded by decisions/0003; robust variants R1-R5 in the A2 document are proposals for Agent 01.
- Adversarial: hyperparameters fixed a priori, drop-top-k and per-regime models not run.
- data/interim/duckdb_tmp and the analysis JSONs live in the shared `data/interim/` (git-ignored).
