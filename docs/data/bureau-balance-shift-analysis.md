# bureau_balance coverage shift - cause analysis (Agent 02, task A2)
Continues `reports/bureau_balance_shift_check.md` and `decisions/0003`. Reproduce: `python -m src.data.bb_shift_analysis`
(writes `data/interim/bb_shift_analysis.json`, `bb_selection_analysis.json`; raw CSVs via DuckDB, 2 threads; LightGBM CPU for the model-based checks).
Every number below comes from that run. The target is used only to show descriptive default rates; nothing here selects features or rows.
**This document is a diagnosis and a PROPOSAL; Agent 01 decides.**

## 1. Answer in one paragraph
bureau_balance presence is **not** a property of the credit (age, type, status, ID range) and **not** a time effect. It is a **per-customer, all-or-nothing flag that belongs to a
"data regime" of the bureau table**: in train, 65% of bureau-holding customers sit in a thin regime where bureau_balance is absent for all their credits **and `bureau.AMT_ANNUITY`
is also missing (99.97% null)**; the other 35% sit in a full regime (bureau_balance present, AMT_ANNUITY 36% null). Test contains almost only the full regime (99.98% of
bureau-holding customers). The shift therefore is larger than the 9 dropped columns: **`bureau_amt_annuity_sum/_mean` (currently in the model feature set) carry the same regime signal**
(PSI 1.23, null 74.0% train vs 21.6% test) and are an almost perfect proxy for bureau_balance presence (90.1% of gain when predicting presence). The most likely mechanism is a dataset
construction artifact (the two files/fields were populated for a customer subset that is much larger in test) - we cannot prove the mechanism from the files, only show where it is and is not.

## 2. Evidence
### 2.1 Size and level of the gap
| | train | test |
|---|---|---|
| bureau credits (application customers only) | 1,465,325 | 251,103 |
| share of credits with >=1 bureau_balance row | 35.73% | 99.89% |
| bureau-holding customers | 263,491 | 42,320 |
| customers with any bureau_balance | 35.00% | 99.98% |
| customers with ALL credits in bureau_balance | 34.93% | 99.43% |
Raw: bureau 1,716,428 rows; bureau_balance covers 817,395 distinct SK_ID_BUREAU (43,041 of those ids are not in bureau, the 3,120,184 orphan rows dropped in the v1 build); all bureau SK_ID_CURR are in application_train/test.

### 2.2 It is a customer-level switch, not a credit-level one
Among customers with >=2 credits and any bureau_balance, the credits are fully covered for 99.75% (train) / 99.37% (test); mean credit share covered among customers with any coverage is 99.96% / 99.91%.
Customer coverage does not depend on how many credits the customer has (train: 33.7% / 34.4% / 34.8% / 36.2% for 1 / 2-3 / 4-6 / 7+ credits; test >=99.8% in every bucket).

### 2.3 What does NOT explain it (train coverage is flat, test is ~100% in every cell)
- Credit age (DAYS_CREDIT): train 0-1y 36.8%, 1-2y 36.4%, 2-4y 36.2%, 4y+ 34.2%; test 99.4% / 100% / 100% / 100%. The bureau_balance window (MONTHS_BALANCE -96..0, avg 33.4 rows/credit) is therefore not the cause.
- Status: train Active 35.7%, Closed 35.8%, Sold 36.4%; test 99.7% / 100% / 100%.
- Credit type: train consumer 35.7%, card 35.4%, car 36.1%, mortgage 37.2%, microloan 49.5%; test 99.9% / 99.97% / 99.97% / 100% / 96.4%.
- SK_ID_CURR: train customer coverage by decile of the id 34.4%-35.7% (no id block); train and test id ranges overlap completely (100,002-456,255 vs 100,001-456,250).
  (Across ALL bureau credits coverage by SK_ID_BUREAU decile does vary 25%-71%, i.e. the bureau_balance file was populated in id batches, consistent with an extraction artifact.)

### 2.4 The regime signature (credit level)
| split | bureau_balance | credits | AMT_ANNUITY null | AMT_CREDIT_MAX_OVERDUE null | DAYS_ENDDATE_FACT null | AMT_CREDIT_SUM_LIMIT null |
|---|---|---|---|---|---|---|
| train | absent | 941,810 | **99.97%** | 62.1% | 37.2% | 31.3% |
| train | present | 523,515 | 36.0% | 69.5% | 37.2% | 37.2% |
| test | present | 250,839 | 38.6% | 70.0% | 35.4% | 40.6% |
| test | absent | 264 | 24.6% | 97.0% | 97.0% | 97.0% |
- In train P(bureau_balance present | AMT_ANNUITY observed) = 99.91%; P(present | AMT_ANNUITY missing) = 16.7%.
- Customers whose credits ALL have AMT_ANNUITY missing: train 69.6%, test 9.7%.
- The other bureau fields look alike across regimes, so the regime is mostly visible through AMT_ANNUITY and bureau_balance. Train "present" resembles test on these fields (annuity null 36.0% vs 38.6%).

### 2.5 Model-based checks (LightGBM CPU, 3-fold, bureau holders only, features = v1 processed minus the 9 dropped columns and the target)
| check | AUC |
|---|---|
| predict "bureau_balance present" inside train | 0.981 (top feature `bureau_amt_annuity_sum`, 90.1% of gain) |
| same, after also removing `bureau_amt_annuity_*` | 0.823 (other bureau/application columns still leak the regime) |
| train(bb present) vs test | 0.889 |
| train(bb absent) vs test | 0.997 |
| all train vs test, after removing BB9 + `bureau_amt_annuity_*` | 0.926 |
So even the "full regime" half of train is not interchangeable with test; the regime is a population-level difference, not only two missing columns.

### 2.6 Relation to the target (train only, descriptive)
Default rate: bureau_balance present 8.14% (92,231), absent 7.51% (171,260), no bureau history 10.12% (44,020). The effect is small but non-zero, which is exactly what a tree model can pick up through NaN.

## 3. Consequences
1. The 9 columns dropped in decisions/0003 are only one visible face. `bureau_amt_annuity_sum/_mean` (PSI 1.23/1.23, in the current feature set, `configs/training.yaml` excludes only `bureau_months_`, `bureau_dpd_`, `bureau_has_bb_sum`) and the new `bureauac_active_annuity_sum` / `bureauac_closed_annuity_sum` (PSI 0.98 / 0.96) carry the same signal.
2. Holdout/OOF scores come from train only, so they do not reveal what happens when the deployment population looks like test (mostly the full regime). Any bureau-derived feature may behave differently there.
3. The cause cannot be proven from the data files; whether production applicants fall in the full or the thin regime is a business/source question (is AMT_ANNUITY / bureau_balance available at scoring time from the bureau provider?).

## 4. Robust-variant proposal (for Agent 01 - nothing applied)
Order = my recommendation; each is testable with the existing protocol (04 runs OOF; 05 reviews).
- **R1 (cheap, do first):** extend the exclusion list to `bureau_amt_annuity_*` and, if the v2 set is adopted, `bureauac_*_annuity_sum`. Re-run baseline OOF to measure the cost (expected small; the columns are mostly a regime proxy).
- **R2 coverage flag as DIAGNOSTIC, not a feature:** `bureau_regime_full = any credit with AMT_ANNUITY observed OR bureau_balance present` per customer. Use it only for reporting (score and AUC by regime) and monitoring (share of regime at scoring time), never as a model input; a model input would learn the train-only 65% thin regime.
- **R3 regime-matched bureau aggregates:** build bureau_balance-derived aggregates only over credits that have bureau_balance and only for customers in the full regime, and keep the rest NaN with no flag; compare OOF restricted to the full regime vs all. Tells whether the information is worth anything when the regime is held constant (decisions/0003 condition a).
- **R4 sufficient-history rule:** if bureau_balance columns are ever reconsidered, require >= N months of history per credit (e.g. months_count >= 6) before a credit contributes; this addresses short-history noise but NOT the regime issue (section 2.3 shows coverage is not age-driven), so it is secondary.
- **R5 evaluation:** report OOF AUC/PR separately for full-regime and thin-regime customers (diagnostic only) so that 05 can quantify how much of the score depends on the regime.
- **Not recommended:** re-weighting or sampling train rows to resemble test (explicitly out of scope: test must not drive selection/weights).
Open question for the data owner / business: confirm whether bureau_balance and AMT_ANNUITY will be populated for new applicants at scoring time.
