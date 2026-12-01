# Adversarial validation train vs test (Agent 02, task A3)
Reproduce: `python -m src.data.adversarial && python -m src.data.adversarial_report` (CPU only).
Label = is_test (train 307,511 vs test 48,744), 345 features of `data/processed_v2` (no TARGET, no SK_ID_CURR), LightGBM CPU 150 trees, lr 0.1, 4 threads, 5-fold stratified, seed 42; runtime 1152.5 s.
**Diagnostic only**: no sample weights, no row selection and no feature selection are derived from it; test stays out of model/threshold choice (CLAUDE.md). AUC 0.5 = train and test indistinguishable; near 1 = a model can tell them apart.

## 1. CV AUC by feature set
| feature set | n features | AUC mean | std | folds | note |
|---|---|---|---|---|---|
| all | 345 | **0.9694** | 0.0006 | 0.9701, 0.9700, 0.9688, 0.9696, 0.9686 | all columns of processed_v2 (base + new) |
| no_bureau_balance9 | 336 | **0.9560** | 0.0012 | 0.9569, 0.9562, 0.9544, 0.9577, 0.9548 | all minus the 9 bureau_balance columns (decisions/0003) |
| base_only | 229 | **0.9655** | 0.0004 | 0.9661, 0.9657, 0.9650, 0.9655, 0.9649 | base (v1) columns only, incl. the 9 |
| new_only | 116 | **0.9157** | 0.0009 | 0.9159, 0.9146, 0.9149, 0.9161, 0.9171 | the 116 new v2 columns only |
| no_bb9_no_new | 220 | **0.9429** | 0.0012 | 0.9442, 0.9432, 0.9413, 0.9440, 0.9419 | base minus the 9 (= current model feature pool before the model's own exclusions) |
| no_bb9_no_annuity | 332 | **0.9215** | 0.0022 | 0.9216, 0.9210, 0.9190, 0.9256, 0.9204 | all minus the 9 and minus bureau annuity columns (`bureau_amt_annuity_*`, `bureauac_*_annuity_sum`) |
| no_bb9_no_annuity_no_new | 218 | **0.9188** | 0.0027 | 0.9203, 0.9182, 0.9158, 0.9232, 0.9167 | base minus the 9 and minus `bureau_amt_annuity_*` |

## 2. Top drifting features (full fit on all columns)
Gain share = share of total gain of the adversarial model; univariate AUC = how well that single column separates train from test (NaN as its own low value, folded to >=0.5).

| rank | column | gain share | univariate AUC | new v2 group |
|---|---|---|---|---|
| 1 | `bureau_months_count_max` | 0.1496 | 0.8236 | - |
| 2 | `bureau_has_bb_sum` | 0.1342 | 0.7507 | - |
| 3 | `bureau_dpd_share_mean` | 0.1137 | 0.7894 | - |
| 4 | `bureauac_closed_annuity_sum` | 0.0625 | 0.6654 | bureauac |
| 5 | `bureau_days_credit_enddate_max` | 0.0494 | 0.5110 | - |
| 6 | `amt_req_credit_bureau_mon` | 0.0490 | 0.5538 | - |
| 7 | `bureau_days_credit_min` | 0.0421 | 0.5019 | - |
| 8 | `bureau_months_oldest_max` | 0.0392 | 0.7883 | - |
| 9 | `bureau_dpd_share_max` | 0.0297 | 0.7905 | - |
| 10 | `bureauac_active_annuity_sum` | 0.0263 | 0.7386 | bureauac |
| 11 | `amt_req_credit_bureau_qrt` | 0.0262 | 0.5986 | - |
| 12 | `amt_credit` | 0.0171 | 0.5612 | - |
| 13 | `amt_goods_price` | 0.0135 | 0.5636 | - |
| 14 | `bureau_months_count_sum` | 0.0125 | 0.8098 | - |
| 15 | `amt_annuity` | 0.0118 | 0.5388 | - |
| 16 | `bureau_amt_annuity_sum` | 0.0114 | 0.7639 | - |
| 17 | `bureauac_active_credit_sum` | 0.0104 | 0.5148 | bureauac |
| 18 | `amt_req_credit_bureau_week` | 0.0084 | 0.5057 | - |
| 19 | `bureauac_active_max_overdue_amt_max` | 0.0077 | 0.5122 | bureauac |
| 20 | `flag_email` | 0.0061 | 0.5530 | - |

Top univariate separators:

| column | univariate AUC | new v2 group |
|---|---|---|
| `bureau_months_count_max` | 0.8236 | - |
| `bureau_months_count_sum` | 0.8098 | - |
| `bureau_dpd_months_max` | 0.7939 | - |
| `bureau_dpd_months_sum` | 0.7921 | - |
| `bureau_dpd_share_max` | 0.7905 | - |
| `bureau_dpd_share_mean` | 0.7894 | - |
| `bureau_months_oldest_max` | 0.7883 | - |
| `bureau_dpd_severe_months_sum` | 0.7836 | - |
| `bureau_amt_annuity_sum` | 0.7639 | - |
| `bureau_amt_annuity_mean` | 0.7625 | - |
| `bureau_has_bb_sum` | 0.7507 | - |
| `bureauac_active_annuity_sum` | 0.7386 | bureauac |
| `bureauac_closed_annuity_sum` | 0.6654 | bureauac |
| `amt_req_credit_bureau_qrt` | 0.5986 | - |
| `ext_source_1` | 0.5711 | - |

## 3. Do the new v2 columns drift?
Total gain share of the 116 new columns in the full adversarial model: **0.1521**.

| group | n | max univariate AUC | mean univariate AUC | total gain share |
|---|---|---|---|---|
| w | 57 | 0.5346 | 0.5087 | 0.0089 |
| trend | 9 | 0.5221 | 0.5087 | 0.0019 |
| prevst | 25 | 0.5437 | 0.5254 | 0.0109 |
| bureauac | 25 | 0.7386 | 0.5264 | 0.1304 |

Ten new columns with the highest univariate AUC:

| column | group | univariate AUC | gain share |
|---|---|---|---|
| `bureauac_active_annuity_sum` | bureauac | 0.7386 | 0.02630 |
| `bureauac_closed_annuity_sum` | bureauac | 0.6654 | 0.06252 |
| `prevst_approved_amt_application_mean` | prevst | 0.5437 | 0.00073 |
| `prevst_approved_annuity_mean` | prevst | 0.5437 | 0.00044 |
| `prevst_approved_amt_application_sum` | prevst | 0.5432 | 0.00046 |
| `prevst_approved_amt_application_max` | prevst | 0.5413 | 0.00035 |
| `prevst_approved_amt_credit_sum` | prevst | 0.5391 | 0.00054 |
| `prevst_approved_amt_credit_mean` | prevst | 0.5385 | 0.00002 |
| `prevst_approved_days_since_last` | prevst | 0.5358 | 0.00213 |
| `w_cc_12m_cnt` | w | 0.5346 | 0.00026 |

## 4. Reading (diagnostic, no action derived here)
- Train and test are almost perfectly separable (0.969 with everything). The 9 bureau_balance columns and the bureau annuity columns are the strongest single separators (section 2; see `bureau-balance-shift-analysis.md` for the cause: a customer-level bureau data regime that is 35% of bureau holders in train, ~100% in test).
- Removing the 9 (decisions/0003) only lowers AUC to 0.956; additionally removing the annuity columns gives 0.921. A very high AUC remains after that, so the population difference is NOT limited to those columns. Which other columns carry it was not isolated in this run (high-gain columns such as `bureau_days_credit_enddate_max`, `bureau_days_credit_min`, `amt_req_credit_bureau_*` have univariate AUC near 0.5 but high gain, i.e. the signal is in interactions/missingness patterns); not run: iterative drop-top-k, per-regime adversarial models.
- New v2 columns: `w_*` (max univariate AUC 0.535), `trend_*` (0.522) and `prevst_*` (0.544) show little drift on their own. The only drifting new columns are `bureauac_active_annuity_sum` / `bureauac_closed_annuity_sum` (annuity regime proxy); the gain share of `bureauac_*` (0.130) is almost entirely those two. Adding all non-annuity new columns moves the no-bb9/no-annuity set from 0.9188 to 0.9215 (+0.0027).
- Caveat: this AUC says nothing about predictive validity of the credit-risk model; it says train-based scores may not transfer unchanged to a test-like population.
- Hyperparameters were fixed a priori (not tuned); fold AUCs vary by <= 0.003, so differences below ~0.003 are noise.
