# Portfolio segments report — `frozenv2`

Data version: `v2-4ca78ce5f83cb` (`data/credit.duckdb`, read-only) · Production bundle: `xgb-frozenv2-20261202-c0b4bb4` (CPU inference only) · Seed: `42` · Chosen `k = 6` (20k train silhouette `0.0697`) · Commit: `18a1041`

> **Governance & decision-support notice:** **segments describe; the calibrated PD decides.** Unsupervised clusters never enter model features, risk thresholds, or lending decisions. Display labels (`Low` → **unrisky**, `Medium` → **needs review**, `High` → **risky**) are decision-support indicators only, never automatic approval or rejection (`needs review` prompts human review by a credit specialist and is never a rejection).

## 1. Protocol & holdout discipline

- **Leakage prevention:** All preprocessing steps (`NullColumnFilter` > 50% null, `SkewLog1pTransformer` skew > 2.0, median `SimpleImputer`, `StandardScaler`) and `KMeans` were fitted strictly on `role='train'` (`v_train`, `n = 246,008`). `target`, `sk_id_curr`, `fold`, `code_gender`, string columns, and drift-excluded prefixes were excluded from clustering inputs; `*_has_history` flags (`bureau_has_history`, `previous_application_has_history`, `pos_cash_balance_has_history`, `credit_card_balance_has_history`, `installments_payments_has_history`) were retained as signal.
- **Holdout discipline:** `role='holdout'` (`v_holdout`, `n = 61,503`) had **zero influence** on `k`, feature filtering, log1p selection, imputation, scaling, or risk thresholds (`low_max = 0.026554`, `medium_max = 0.194462`). Holdout rows were scored once in predict-only mode with the frozen `artifacts/segments/frozenv2/pipeline.joblib` pipeline and frozen CPU supervised bundle. `application_test` was not used.
- **Kept numeric features:** `234` kept out of `316` numeric candidates (`82` dropped for >50% train missingness; `136` skewed non-negative columns log1p-transformed).

## 2. Selecting `k` on train (20k fixed sample + business readability)

| k | Silhouette (20k train) | Train inertia | Min share | Max share | Segments >= 2% | Splinters < 1% |
|---|---|---|---|---|---|---|
| 4 | 0.0911 | 49,452,929 | 1.10% | 53.93% | 3 | 0 |
| 6 | 0.0697 | 47,813,413 | 0.31% | 42.22% | 5 | 1 |
| 8 | 0.0383 | 45,698,312 | 0.27% | 28.62% | 5 | 1 |
| 10 | 0.0289 | 45,305,181 | 0.31% | 20.97% | 9 | 1 |

**Selection rationale:** Raw 20k silhouette peaked at k=4 (0.0911, with 3 segments >=2% share and max share 53.9%), whereas k=6 (silhouette 0.0697) provided 5 substantial segments (max share 42.2%) with clear business separation and without splintering into 10-way micro-buckets.

## 3. Holdout portfolio overview by segment (`v_holdout`, predict-only)

Overall holdout (`n = 61,503`): observed default rate **8.07%**, mean calibrated PD **8.08%**, band mix **unrisky** (`Low`) 30.0% · **needs review** (`Medium`) 60.0% · **risky** (`High`) 10.0%.

| Segment (business profile) | Holdout n | Portfolio share | Default rate | Mean cal. PD | unrisky (Low) | needs review (Medium) | risky (High) |
|---|---|---|---|---|---|---|---|
| Segment S1: First-time / no prior internal loans | 3,169 | 5.15% | 5.71% | 5.65% | 44.1% | 50.5% | 5.4% |
| Segment S2: Repeat POS & instalment borrowers, larger-ticket / higher-income loans | 15,489 | 25.18% | 6.85% | 6.84% | 36.0% | 56.5% | 7.4% |
| Segment S3: Active credit-card usage | 12,158 | 19.77% | 7.84% | 7.73% | 29.3% | 62.1% | 8.6% |
| Segment S4: Light internal loan history, smaller-ticket loans | 26,058 | 42.37% | 8.25% | 8.33% | 28.4% | 61.2% | 10.4% |
| Segment S5: POS past-due history, repeat POS & instalment borrowers | 205 | 0.33% | 16.59% | 12.80% | 13.7% | 66.8% | 19.5% |
| Segment S6: Late or underpaid instalments, repeat POS & instalment borrowers | 4,424 | 7.19% | 13.22% | 13.47% | 10.9% | 66.0% | 23.2% |

## 4. Distinguishing borrower characteristics per segment

### Segment S1: First-time / no prior internal loans (`n = 3,169`, 5.15% of holdout · default 5.71% · mean PD 5.65%)

- **Calibrated PD band shares** (decision support, not automatic approve/reject): **unrisky** (`Low`) 44.1%, **needs review** (`Medium`) 50.5%, **risky** (`High`) 5.4%.
- **Top 5 distinguishing features** (standardized mean difference vs holdout population):
  1. Little or no installments history (SMD -4.15) — `installments_payments_has_history`
  1. Little or no previous application history (SMD -4.09) — `previous_application_has_history`
  1. Little or no pos/cash history (SMD -3.95) — `pos_cash_balance_has_history`
  1. Lower number of previous applications (median 0.00 vs 3.00, SMD -2.09) — `previous_application_sk_id_prev_count`
  1. Lower approved previous applications: count (median 0.00 vs 2.00, SMD -1.32) — `prevst_approved_cnt`

### Segment S2: Repeat POS & instalment borrowers, larger-ticket / higher-income loans (`n = 15,489`, 25.18% of holdout · default 6.85% · mean PD 6.84%)

- **Calibrated PD band shares** (decision support, not automatic approve/reject): **unrisky** (`Low`) 36.0%, **needs review** (`Medium`) 56.5%, **risky** (`High`) 7.4%.
- **Top 5 distinguishing features** (standardized mean difference vs holdout population):
  1. Higher previous application: amount goods price (maximum) (median 450,000.00 vs 205,227.00, SMD +0.79) — `previous_application_amt_goods_price_max`
  1. Higher previous application: amount goods price (average) (median 249,387.00 vs 128,648.62, SMD +0.77) — `previous_application_amt_goods_price_mean`
  1. Higher installments: average payment made (median 22,349.52 vs 12,224.25, SMD +0.77) — `installments_payments_amt_payment_mean`
  1. Higher installments: average installment due (median 22,323.42 vs 12,562.21, SMD +0.76) — `installments_payments_amt_instalment_mean`
  1. Higher previous application: amount credit (maximum) (median 513,634.50 vs 225,000.00, SMD +0.75) — `previous_application_amt_credit_max`

### Segment S3: Active credit-card usage (`n = 12,158`, 19.77% of holdout · default 7.84% · mean PD 7.73%)

- **Calibrated PD band shares** (decision support, not automatic approve/reject): **unrisky** (`Low`) 29.3%, **needs review** (`Medium`) 62.1%, **risky** (`High`) 8.6%.
- **Top 5 distinguishing features** (standardized mean difference vs holdout population):
  1. Higher credit card months (last 12 months) (median 11.00 vs 0.00, SMD +1.60) — `w_cc_12m_cnt`
  1. Higher credit card months (last 6 months) (median 6.00 vs 0.00, SMD +1.60) — `w_cc_6m_cnt`
  1. More likely to have credit card records (SMD +1.58) — `credit_card_balance_has_history`
  1. Higher credit card: number of cards (median 1.00 vs 0.00, SMD +1.57) — `credit_card_balance_sk_id_prev_nunique`
  1. Higher credit card: number of monthly records (median 25.00 vs 0.00, SMD +1.56) — `credit_card_balance_sk_id_prev_count`

### Segment S4: Light internal loan history, smaller-ticket loans (`n = 26,058`, 42.37% of holdout · default 8.25% · mean PD 8.33%)

- **Calibrated PD band shares** (decision support, not automatic approve/reject): **unrisky** (`Low`) 28.4%, **needs review** (`Medium`) 61.2%, **risky** (`High`) 10.4%.
- **Top 5 distinguishing features** (standardized mean difference vs holdout population):
  1. Lower previous application: amount credit (total) (median 143,754.75 vs 428,625.00, SMD -0.86) — `previous_application_amt_credit_sum`
  1. Lower approved previous applications: total credit granted (median 122,980.50 vs 317,367.00, SMD -0.85) — `prevst_approved_amt_credit_sum`
  1. Lower previous application: amount credit (maximum) (median 98,811.00 vs 225,000.00, SMD -0.83) — `previous_application_amt_credit_max`
  1. Lower installments: total amount due (median 128,876.90 vs 326,751.26, SMD -0.82) — `installments_payments_amt_instalment_sum`
  1. Lower installments: total amount paid (median 126,219.74 vs 317,430.29, SMD -0.82) — `installments_payments_amt_payment_sum`

### Segment S5: POS past-due history, repeat POS & instalment borrowers (`n = 205`, 0.33% of holdout · default 16.59% · mean PD 12.80%)

- **Calibrated PD band shares** (decision support, not automatic approve/reject): **unrisky** (`Low`) 13.7%, **needs review** (`Medium`) 66.8%, **risky** (`High`) 19.5%.
- **Top 5 distinguishing features** (standardized mean difference vs holdout population):
  1. Higher pos mean days past due (last 6 months) (median 1,624.83 vs 0.00, SMD +16.34) — `w_pos_6m_dpd_mean`
  1. Higher pos mean days past due (last 12 months) (median 1,296.42 vs 0.00, SMD +15.61) — `w_pos_12m_dpd_mean`
  1. Higher pos max days past due (last 6 months) (median 2,176.00 vs 0.00, SMD +15.35) — `w_pos_6m_dpd_max`
  1. Higher pos past-due month rate (last 6 months) (median 1.00 vs 0.00, SMD +13.61) — `w_pos_6m_dpd_rate`
  1. Higher pos max days past due (last 12 months) (median 2,176.00 vs 0.00, SMD +13.36) — `w_pos_12m_dpd_max`

### Segment S6: Late or underpaid instalments, repeat POS & instalment borrowers (`n = 4,424`, 7.19% of holdout · default 13.22% · mean PD 13.47%)

- **Calibrated PD band shares** (decision support, not automatic approve/reject): **unrisky** (`Low`) 10.9%, **needs review** (`Medium`) 66.0%, **risky** (`High`) 23.2%.
- **Top 5 distinguishing features** (standardized mean difference vs holdout population):
  1. Higher late instalments (last 6 months) (median 2.00 vs 0.00, SMD +2.87) — `w_inst_6m_late_cnt`
  1. Higher late instalments (last 3 months) (median 1.00 vs 0.00, SMD +2.82) — `w_inst_3m_late_cnt`
  1. Higher max days late (last 3 months) (median 3.00 vs 0.00, SMD +2.82) — `w_inst_3m_late_days_max`
  1. Higher max days late (last 6 months) (median 4.00 vs 0.00, SMD +2.79) — `w_inst_6m_late_days_max`
  1. Higher late instalment rate (last 6 months) (median 0.25 vs 0.00, SMD +2.79) — `w_inst_6m_late_rate`

## 5. Cluster-only vs supervised model comparison (validation fold 0)

Measured strictly on `v_train` validation `fold = 0` (`n = 49,202`; cluster models fitted on `fold != 0` only, supervised score taken from out-of-fold predictions trained on `fold != 0`; holdout never used):

| Scoring approach (fold 0) | Validation n | ROC-AUC | Binary risky/unrisky ROC-AUC | PR-AUC | Prior reference AUC |
|---|---|---|---|---|---|
| Cluster-only KMeans (k=2, train-fold empirical rate) | 49202 | 0.5072 | 0.5072 | 0.0818 | 0.504 |
| Cluster-only KMeans (k=6, train-fold empirical rate) | 49202 | 0.5396 | 0.5298 | 0.0924 | — |
| Cluster-only KMeans (k=20, train-fold empirical rate) | 49202 | 0.6042 | 0.5762 | 0.1118 | 0.618 |
| Supervised production model (XGBoost OOF on fold 0) | 49202 | 0.7906 | — | 0.2793 | 0.795 |

**Conclusion:** Unsupervised KMeans captures coarse socio-demographic and credit-utilization groupings but leaves substantial default risk unseparated compared with the calibrated 354-feature XGBoost model. Therefore, **segments describe; the calibrated PD decides**.

## 6. Demographic & proxy-bias audit (statistical audit only, not proof of fairness)

`code_gender` is excluded from both clustering and the supervised model (`decisions/0002`). Age (`days_birth` / `ft_age_years`) and region (`region_rating_client`) remain correlated with credit history length and observed default rates; the supervised model's holdout age High-band gap (`14.1 -> 15.0 pp`: `<30` High 17.8% vs `60+` High 2.8%) remains an open governance item requiring business and legal review.

### 6.1 Age-group mix by segment (vs holdout population)

| Group / Segment | <30 | 30-39 | 40-49 | 50-59 | 60+ |
|---|---|---|---|---|---|
| Holdout population | 14.5% | 26.8% | 24.9% | 22.1% | 11.7% |
| Segment S1: First-time / no prior internal loans | 19.2% | 26.5% | 20.6% | 22.3% | 11.3% |
| Segment S2: Repeat POS & instalment borrowers, larger-ticket / higher-income loans | 10.0% | 22.5% | 24.8% | 24.9% | 17.8% |
| Segment S3: Active credit-card usage | 8.9% | 28.3% | 30.1% | 25.2% | 7.4% |
| Segment S4: Light internal loan history, smaller-ticket loans | 19.3% | 28.6% | 23.1% | 19.2% | 9.9% |
| Segment S5: POS past-due history, repeat POS & instalment borrowers | 6.3% | 29.3% | 22.4% | 26.8% | 15.1% |
| Segment S6: Late or underpaid instalments, repeat POS & instalment borrowers | 14.1% | 27.4% | 24.7% | 21.1% | 12.8% |

### 6.2 Region rating & gender (audit-only) mix by segment

| Group / Segment | Region 1 | Region 2 | Region 3 | Gender F (audit) | Gender M (audit) |
|---|---|---|---|---|---|
| Holdout population | 10.5% | 73.7% | 15.8% | 66.0% | 34.1% |
| Segment S1: First-time / no prior internal loans | 17.7% | 71.6% | 10.7% | 58.4% | 41.6% |
| Segment S2: Repeat POS & instalment borrowers, larger-ticket / higher-income loans | 11.4% | 71.3% | 17.3% | 68.2% | 31.8% |
| Segment S3: Active credit-card usage | 11.9% | 74.5% | 13.6% | 68.0% | 32.0% |
| Segment S4: Light internal loan history, smaller-ticket loans | 8.5% | 75.1% | 16.4% | 64.3% | 35.7% |
| Segment S5: POS past-due history, repeat POS & instalment borrowers | 6.3% | 76.6% | 17.1% | 64.4% | 35.6% |
| Segment S6: Late or underpaid instalments, repeat POS & instalment borrowers | 9.7% | 73.9% | 16.4% | 67.8% | 32.2% |

### 6.3 Proxy dominance flags (`segment share > 2.0x population share`)

Plain audit finding: No substantive demographic subgroup (`pop_share >= 0.5%`, excluding missing/unknown) exceeded `2.0x` of its holdout population share across `age_group`, `region_rating_client`, or `code_gender`. Peak observed over-representation is `1.69x` (`region_rating_client = Region 1` at 17.7% in `S1` vs 10.5% in the holdout population). Moderate demographic skew across segments still exists (see tables above), and statistical parity or fairness is not claimed.
