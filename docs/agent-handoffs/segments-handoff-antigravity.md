# Handoff: Portfolio Segments (Unsupervised Clustering) & Risk Display Labels

**Author:** Antigravity (Senior ML / Python Engineering Session)  
**Branch:** `segments` (cut from `improvements` at `cb8f07c`; never merged to `main`, `deployment`, or `k-means`)  
**Data store & version:** `data/credit.duckdb` (`data_version = v2-4ca78ce5f83cb`, read-only)  
**Supervised production bundle:** `artifacts/models/xgb-frozenv2-20261202-c0b4bb4` (354 features, 3,178 trees, Platt-calibrated PD, CPU inference)  
**Runtime & seed:** Python `3.13.9` (`.venv`), `scikit-learn 1.9.1`, `xgboost 3.4.1`, `streamlit 1.67.0`, fixed `seed = 42`  
**Core governance rule:** **"segments describe; the calibrated PD decides."**

---

## 1. Executive Summary

This work adds two strictly governed, non-invasive layers on top of the validated credit-risk platform:

1. **Single-source-of-truth human display labels (`src/evaluation/band_labels.py`):**
   - Maps internal risk bands (`Low` / `Medium` / `High`) to human-readable decision-support labels (`Low` → **unrisky**, `Medium` → **needs review**, `High` → **risky**) across the Streamlit UI (`app/`) and Demo Bank website (`bank-website/frontend/` via `/bank/credit-check` and `/bank/apply`).
   - Preserves all core API schemas (`api/schemas.py`), internal band enums, model bundles, and frozen risk thresholds (`low_max = 0.02655402578536204`, `medium_max = 0.19446223450040345`).
   - Enforces visible decision-support disclaimers everywhere a label appears: **needs review** routes an application to a human credit specialist and is **never** worded or treated as an automatic rejection.

2. **Analysis-only unsupervised portfolio segmentation (`src/analysis/segments.py`):**
   - Answers *"WHO is inside each risk band?"* using a leak-free, single scikit-learn `Pipeline` (`NullColumnFilter` >50% null drop + protected/drift exclusions → `SkewLog1pTransformer` skew > 2 → median `SimpleImputer` → `StandardScaler` → `KMeans(k=6, random_state=42, n_init=5)`) fitted **strictly on `role='train'` (`v_train`, 246,008 rows)** with **zero access to `target` or `code_gender`**.
   - Evaluates `k ∈ {4, 6, 8, 10}` via 20,000-row fixed-sample silhouette score and business readability rules, saves the frozen pipeline under `artifacts/segments/frozenv2/` (git-ignored), benchmarks cluster-only risk ranking vs. supervised XGBoost out-of-fold predictions on validation `fold 0` (`n = 49,202`), and scores `role='holdout'` (`v_holdout`, `n = 61,503`) **once in predict-only CPU mode** to produce `reports/segments_frozenv2.md` and `reports/segments_frozenv2.json`.
   - Adds a read-only `"Portfolio Segments"` page to Streamlit (`app/segments_view.py`) that reads only the precomputed JSON report (zero model fitting, zero DuckDB queries, zero API calls).

---

## 2. File Map & Commit History on `segments`

### 2.1 Created & Modified Files (vs. `improvements` `cb8f07c`)

| Path | Status | Purpose |
|---|---|---|
| `src/evaluation/band_labels.py` | Created | Immutable `BAND_LABELS` (`MappingProxyType`) + `label(band)` / `labels(bands)` — single source of truth for `unrisky` / `needs review` / `risky`. |
| `src/analysis/__init__.py` | Created | Package init for analysis-only unsupervised modules. |
| `src/analysis/segments.py` | Created | Train-only sklearn `Pipeline` (`NullColumnFilter`, `SkewLog1pTransformer`, `SimpleImputer`, `StandardScaler`, `KMeans`), `k` selector, fold-0 benchmark, SMD business-language translator, proxy-bias auditor, Markdown/JSON writer, and CLI (`python -m src.analysis.segments`). |
| `app/segments_view.py` | Created | Read-only Streamlit view for `"Portfolio Segments"` (`@st.cache_data` loader over `reports/segments_frozenv2.json`; `SEGMENTS_REPORT_JSON` env override for tests). |
| `app/streamlit_app.py` | Modified | Wired `band_labels` into `Single Applicant` and `Batch / Portfolio` with non-rejection disclaimers; registered `"Portfolio Segments"` in `PAGES`. |
| `api/main.py` | Modified | User-approved Option A: added `"risk_band_label"` and `"band_labels"` (imported from `band_labels.py`) to `assess()` for `POST /bank/credit-check` and `POST /bank/apply`. Core `/predict`, `/predict/batch`, `/explain`, `/model-info` untouched. |
| `bank-website/frontend/src/api.ts` | Modified | Added optional `risk_band_label?: string` and `band_labels?: Record<RiskBand, string>` to `CreditResult`. |
| `bank-website/frontend/src/Result.tsx` | Modified | Renders server-supplied `risk_band_label` and progress-bar `band_labels` ticks (with fallback and zero duplicated label literals in TypeScript) + explicit non-rejection specialist-review disclaimer. |
| `reports/segments_frozenv2.md` | Created | Deterministic Markdown holdout segment report, top-5 SMD features per persona, fold-0 benchmark, and demographic proxy-bias audit. |
| `reports/segments_frozenv2.json` | Created | Structured JSON payload consumed by `app/segments_view.py`. |
| `reports/segments_methodology_and_importance.docx` | Created (untracked) | Executive/thesis Word document detailing clustering importance, zero-target design, methodology, and measured tables. |
| `tests/unit/test_band_labels.py` | Created | Unit, literal-deduplication (scans `src/`, `app/`, `api/`, `bank-website/frontend/src/`), Streamlit `AppTest`, and `/bank/*` vs `/predict` contract tests. |
| `tests/unit/test_segments.py` | Created | Synthetic-only unit tests for `NullColumnFilter`, `SkewLog1pTransformer`, joblib predict-only holdout hygiene, `k` selection, fold-0 benchmark, and proxy audit. |
| `tests/smoke/test_app_segments.py` | Created | Streamlit `AppTest` smoke tests for `"Portfolio Segments"` (synthetic fixture, missing-file graceful state, real report check, and HTTP-call prohibition check). |
| `tests/integration/test_bundle_v2.py` | Modified | Synced 1 file from `deployment` (`b03def9`) so status-gate tests accept the already-approved `xgb-frozenv2-20261202-c0b4bb4` bundle on disk. |
| `docs/improvement-log.md` | Modified | Appended `SEG-01` analysis-only summary row. |
| `README.md` | Modified | User-approved update documenting portfolio segments, display labels, CLI, Demo Bank UI run steps, and `244 passed, 1 skipped` test count. |
| `artifacts/segments/frozenv2/` | Local (git-ignored) | `pipeline.joblib` (fitted train-only sklearn `Pipeline`) + `config.json` (seed, `k`, kept/dropped/log1p columns, candidate silhouettes, commit SHA). |

### 2.2 Commit History on `segments`

1. `971c543` — `[segments] Sync test_bundle_v2 with approved bundle status (b03def9)`
2. `2346528` — `[segments] Add band_labels display mapping and wire into Streamlit UI`
3. `2a1009a` — `[segments] Add train-only portfolio segments pipeline, CLI, and unit tests`
4. `18a1041` — `[segments] Filter missing/tiny cells in proxy dominance audit`
5. `83994a4` — `[segments] Add frozenv2 segments report, Streamlit page, tests, and log entry`
6. `f325b76` — `[segments] Expose risk_band_label on bank endpoints and render in Result.tsx`
7. `af977ec` — `[segments] Document portfolio segments, display labels, and bank UI in README`

---

## 3. How the Unsupervised Clustering Works End-to-End

### 3.1 Zero-Target & Zero-Leakage Protocol

Because clustering is an unsupervised task, **`target` is never used to form clusters**, and **`role='holdout'` never influences any parameter or design choice**. Separation is enforced at three levels:

1. **Read-only DuckDB column projection (`select_candidate_columns` & `load_role_features_and_audit`):**
   - Connects to `data/credit.duckdb` with `read_only=True` and queries **only** needed columns instead of loading all 347 columns blindly.
   - Strips `FORBIDDEN_COLUMNS = {"sk_id_curr", "target", "fold", "code_gender"}`, 15 string/categorical columns, and 13 drift-excluded prefixes from `configs/training.yaml` (`bureau_months_`, `bureau_dpd_`, `bureau_has_bb_sum`, `bureau_amt_annuity_`, `bureauac_active_annuity_`, `bureauac_closed_annuity_` per `decisions/0003` & `0007`), leaving **316** numeric candidate features.
   - Asserts `"target" not in X.columns and "code_gender" not in X.columns`.
2. **In-pipeline defense (`NullColumnFilter.fit`):**
   - Even if a caller passes a DataFrame containing `target` or `code_gender`, `NullColumnFilter` drops them and asserts neither appears in `kept_columns_`.
3. **Strict 3-way split discipline:**
   - **`role='train'` (`v_train`, `n = 246,008`):** Used exclusively to fit the final `Pipeline` (`pipe.fit(X_train)` with no `y` argument) and select `k`.
   - **Validation `fold 0` (`v_train` split into `fold != 0` [196,806 rows] vs. `fold == 0` [49,202 rows]):** Used exclusively for the honest cluster-only vs. supervised model AUC benchmark. Cluster pipelines are fitted on `fold != 0` only; empirical cluster default rates are computed on `fold != 0` only and mapped to `fold == 0`; supervised XGBoost scores on `fold == 0` come from genuine out-of-fold predictions (`oof_predictions.parquet`), avoiding in-sample refit bias.
   - **`role='holdout'` (`v_holdout`, `n = 61,503`):** Opened **once** in predict-only mode (`saved_pipe.predict(X_holdout)` + CPU `force_cpu(model.joblib)` + `calibrator.joblib`) solely to describe the final segments.
   - **`application_test` (`n = 48,744`, no target):** Never loaded or used.

> **Where is `target` used?** Only **post-hoc** after cluster assignments are frozen, to report each holdout segment's observed default rate alongside its mean calibrated PD and to compute out-of-sample ROC-AUC/PR-AUC on validation `fold 0`.

### 3.2 The 5-Step Scikit-Learn `Pipeline` (`build_segment_pipeline`)

All preprocessing and clustering live inside **one** `sklearn.pipeline.Pipeline` fitted on `role='train'`:

| Step | Class / Configuration | Measured Effect on Train (`n = 246,008`) | Statistical & Engineering Rationale |
|---|---|---|---|
| **1** | `NullColumnFilter(max_null_rate=0.50)` | `316` candidates → **234** kept, **82** dropped (`>50%` null); all **5** `*_has_history` flags retained | Unlike tree splits in XGBoost, Euclidean distance in KMeans requires numeric coordinates. Imputing columns that are 60–75% missing (e.g., building dimensions, `own_car_age`) collapses most rows onto one artificial constant and distorts post-scaling variance. Keeping `*_has_history` binary indicators preserves missingness as signal. |
| **2** | `SkewLog1pTransformer(skew_threshold=2.0)` | Applies $\ln(1 + \max(x, 0))$ to **136** non-negative columns with train skewness $> 2.0$; negative day offsets untouched | Financial variables contain real extreme outliers (e.g., `amt_income_total` up to `117,000,000`). Deleting rows would bias the portfolio; `log1p` compresses heavy right tails so squared Euclidean distance does not waste centroids isolating tiny millionaire tails. Clipping unseen tiny negatives at `0.0` prevents `NaN` crashes at predict time. |
| **3** | `SimpleImputer(strategy="median")` | Imputes remaining $\le 50\%$ missing values with train medians | Resistant to residual skewness compared with mean imputation. |
| **4** | `StandardScaler()` | Zero mean, unit variance ($\mu_{\text{train}} = 0, \sigma_{\text{train}} = 1$) across all 234 features | KMeans minimizes $\sum_j (z_{ij} - \mu_{kj})^2$. Without standardization, large currency amounts (`100,000+`) would drown out `0–1` bureau scores (`ext_source_2/3`), delinquency rates, and binary `*_has_history` flags. |
| **5** | `KMeans(n_clusters=6, random_state=42, n_init=5)` | Converges deterministically on `246,008 × 234` on CPU | Scales linearly $O(n \cdot k \cdot d \cdot i)$, supports exact out-of-sample `.predict(X_holdout)` via nearest centroid (unlike agglomerative clustering or DBSCAN), and yields convex centroids explainable via Standardized Mean Differences (SMD). |

### 3.3 Why KMeans Over Other Unsupervised Methods

- **vs. Agglomerative Hierarchical Clustering:** Requires $O(n^2)$ pairwise memory (~480 GB float64 matrix for `246,008` rows) and has no native `.predict()` for unseen holdout rows.
- **vs. DBSCAN / HDBSCAN:** Suffers from distance concentration in `234` dimensions, marks large fractions of valid credit applicants as `"noise (-1)"`, and is brittle across mixed binary (`*_has_history`) and continuous financial axes.
- **vs. Full-Covariance Gaussian Mixture Models (GMM):** Estimating $k$ full `234 × 234` covariance matrices (`27,495` parameters per cluster) is ill-conditioned on zero-inflated delinquency counts, whereas spherical KMeans after `log1p` + `StandardScaler` is fast, stable, and directly interpretable.

### 3.4 Standardized Mean Difference (SMD) & Human Business Translation

For each segment $s$ and feature $j$ in preprocessed standardized space $Z$:
$$\text{SMD}_{s,j} = \frac{\bar{Z}_{s,j} - \bar{Z}_{\text{pop},j}}{\sigma_{Z_{\text{pop},j}}}$$
Top 5 features by $|\text{SMD}_{s,j}|$ are translated into plain business language using `configs/feature_display_names.yaml` plus domain-aware direction rules in `humanize_feature_difference()`:
- **Negative time-offset inversion:** Home Credit stores `days_birth`, `days_employed`, `days_registration`, `days_id_publish`, `days_last_phone_change`, `*_months_balance_*`, `*_days_credit*`, and `*_days_decision*` as negative offsets prior to application (`-22,000` days = older / longer tenure; `-9,000` days = younger / shorter tenure). Positive SMD on `days_birth` is translated accurately as **"Younger applicants"** (with median age in years), never misleadingly as *"higher Age (days)"*.
- **`*_has_history` flags:** Translated as *"More likely to have [source] records"* vs. *"Little or no [source] history"*.
- **Automatic persona headlines (`build_segment_persona`):** Synthesizes top SMD themes into human segment titles (`Segment S1: First-time / no prior internal loans`, etc.), ordered deterministically `S1 → S6` from lowest to highest mean calibrated PD.

---

## 4. Complete Measured Results (Real Commands Only)

All metrics below were produced by running:
```powershell
Remove-Item Env:DATABASE_URL -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m src.analysis.segments --tag frozenv2
```

### 4.1 Choosing `k` on Train (`role='train'`, `n = 246,008`, fixed 20k sample `seed = 42`)

Exact $O(n^2)$ silhouette on `246,008` rows would compute ~60 billion pairs; evaluating on a fixed sorted 20,000-row random subsample (`seed = 42`) provides deterministic cluster-compactness metrics in seconds:

| Candidate `k` | 20k Train Silhouette | Train Inertia | Min Cluster Share | Max Cluster Share | Segments `>= 2%` | Splinters `< 1%` |
|---:|---:|---:|---:|---:|---:|---:|
| `4` | `0.0911` | `49,452,929` | `1.10%` | `53.93%` | `3` | `0` |
| **`6` (Chosen)** | **`0.0697`** | **`47,813,413`** | **`0.31%`** | **`42.22%`** | **`5`** | **`1`** |
| `8` | `0.0383` | `45,698,312` | `0.27%` | `28.62%` | `5` | `1` |
| `10` | `0.0289` | `45,305,181` | `0.31%` | `20.97%` | `9` | `1` |

**Why `k = 6` was selected:** While `k = 4` achieved a slightly higher raw silhouette (`0.0911`), it left **53.93%** of the entire portfolio lumped inside one undifferentiated bucket (only 3 segments `>= 2%` share). Moving to `k = 6` (`0.0697` silhouette, well above `k = 8`'s `0.0383` drop-off) separated the portfolio into **5 substantial borrower personas** (max share `42.22%`) plus **1 acute chronic-POS-arrears tail** (`0.33%`) without fragmenting into 10 micro-buckets.

### 4.2 Holdout Portfolio Segments (`role='holdout'`, `n = 61,503`, Predict-Only, CPU Bundle)

Overall holdout baseline: observed default rate **8.07%**, mean calibrated PD **8.08%**, risk band mix **unrisky** (`Low`) **30.0%** · **needs review** (`Medium`) **60.0%** · **risky** (`High`) **10.0%**.

| Segment Persona | Holdout `n` | Share | Observed Default | Mean Cal. PD | Calib. Gap (`PD − Def`) | unrisky (`Low`) | needs review (`Medium`) | risky (`High`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **S1:** First-time / no prior internal loans | `3,169` | `5.15%` | `5.71%` | `5.65%` | `-0.06 pp` | `44.1%` | `50.5%` | `5.4%` |
| **S2:** Repeat POS & instalment borrowers, larger-ticket / higher-income loans | `15,489` | `25.18%` | `6.85%` | `6.84%` | `-0.01 pp` | `36.0%` | `56.5%` | `7.4%` |
| **S3:** Active credit-card usage | `12,158` | `19.77%` | `7.84%` | `7.73%` | `-0.11 pp` | `29.3%` | `62.1%` | `8.6%` |
| **S4:** Light internal loan history, smaller-ticket loans | `26,058` | `42.37%` | `8.25%` | `8.33%` | `+0.08 pp` | `28.4%` | `61.2%` | `10.4%` |
| **S5:** POS past-due history, repeat POS & instalment borrowers | `205` | `0.33%` | `16.59%` | `12.80%` | **`-3.79 pp`** | `13.7%` | `66.8%` | `19.5%` |
| **S6:** Late or underpaid instalments, repeat POS & instalment borrowers | `4,424` | `7.19%` | `13.22%` | `13.47%` | `+0.25 pp` | `10.9%` | `66.0%` | `23.2%` |

**Top distinguishing features per segment (SMD vs. holdout population):**
- **S1 (`5.15%`):** No instalments history (`SMD -4.15`), no previous application history (`SMD -4.09`), no POS/cash history (`SMD -3.95`), median `0` vs `3` prior applications (`SMD -2.09`).
- **S2 (`25.18%`):** Higher max previous goods price (`450,000` vs `205,227`, `SMD +0.79`), higher mean previous goods price (`249,387` vs `128,649`, `SMD +0.77`), higher average instalment payments (`22,350` vs `12,224`, `SMD +0.77`).
- **S3 (`19.77%`):** Active credit-card months in last 12m (`11` vs `0`, `SMD +1.60`) and last 6m (`6` vs `0`, `SMD +1.60`), `credit_card_balance_has_history` (`SMD +1.58`), median `25` monthly card records vs `0` (`SMD +1.56`).
- **S4 (`42.37%`):** Smaller cumulative previous credit (`143,755` vs `428,625`, `SMD -0.86`), lower total approved credit (`122,981` vs `317,367`, `SMD -0.85`), lower max previous credit (`98,811` vs `225,000`, `SMD -0.83`).
- **S5 (`0.33%`):** Extreme chronic POS delinquency — POS mean days past due in last 6m (`1,625` vs `0`, `SMD +16.34`) and last 12m (`1,296` vs `0`, `SMD +15.61`), POS max DPD (`2,176` days, `SMD +15.35`).
- **S6 (`7.19%`):** Recent late instalments in last 6m (`median 2` vs `0`, `SMD +2.87`) and last 3m (`median 1` vs `0`, `SMD +2.82`), max days late in 3m–6m (`3–4` days vs `0`, `SMD +2.82`).

### 4.3 Cluster-Only vs. Supervised Model Comparison (Validation `fold 0`, `n = 49,202`)

 Raw classification "accuracy" is deliberately not used: with an `8.07%` default rate, predicting *"everyone is unrisky"* yields `91.93%` accuracy while catching `0%` of defaults. Discrimination is measured via ROC-AUC and PR-AUC on `v_train` `fold == 0` (fitted strictly on `fold != 0`):

| Scoring Approach (`fold == 0`, `n = 49,202`) | ROC-AUC | Binary Risky/Unrisky ROC-AUC | PR-AUC (base `0.0807`) | Prior Reference ROC-AUC |
|---|---:|---:|---:|---:|
| Cluster-only KMeans (`k = 2`, train-fold empirical rate) | **0.5072** | `0.5072` | `0.0818` | `0.504` |
| Cluster-only KMeans (`k = 6`, chosen portfolio `k`) | **0.5396** | `0.5298` | `0.0924` | — |
| Cluster-only KMeans (`k = 20`, fine-grained benchmark) | **0.6042** | `0.5762` | `0.1118` | `0.618` |
| **Supervised XGBoost (`xgb-frozenv2` OOF on `fold 0`)** | **0.7906** | — | **0.2793** | `0.795` *(holdout `0.7946`)* |

**Why `0.5396` ROC-AUC does NOT mean clustering failed:** Unsupervised Euclidean distance groups applicants by *financial profile and credit-history structure* (first-time vs. cardholder vs. high-ticket repeat borrower), not by target labels. Within every lifestyle group, individual bureau scores and ratios still separate good payers from defaulters — which is why supervised XGBoost achieves `0.7906` (`0.7946` holdout) and why **segments describe; the calibrated PD decides**.

### 4.4 Fairness & Proxy-Bias Audit (`segment_share / pop_share > 2.0x`)

- `code_gender` is excluded from both KMeans and supervised XGBoost (`decisions/0002`).
- Across all 6 holdout segments and all substantive demographic subgroups (`pop_share >= 0.5%`, excluding `n = 1` `code_gender = unknown` row) for `age_group` (`<30`, `30-39`, `40-49`, `50-59`, `60+`), `region_rating_client` (`Region 1..3`), and audit-only `code_gender` (`F`, `M`), **0 cells exceeded `2.0x` population share**.
- Highest observed concentrations:
  1. `Region 1` in **S1**: `17.7%` vs. `10.5%` population (**`1.69x`**)
  2. `age_group = 60+` in **S2**: `17.8%` vs. `11.7%` population (**`1.52x`**)
  3. `age_group = <30` in **S4**: `19.3%` vs. `14.5%` population (**`1.33x`**) and **S1**: `19.2%` (**`1.33x`**)
  4. `code_gender = M` in **S1**: `41.6%` vs. `34.1%` population (**`1.22x`**)
- **Open project governance issue preserved:** The supervised model's holdout age High-band disparity (`14.1 → 15.0 pp`, `<30` High `17.8%` vs. `60+` High `2.8%`) remains an open legal/business review item (`decisions/0004`). Statistical audit is **not** a claim or proof of fairness.

---

## 5. Why `"Segments Describe; the Calibrated PD Decides"` Is Industry Best Practice (Implemented vs. Roadmap)

Combining a calibrated supervised PD scorer with an isolated, zero-target unsupervised segmentation layer is a standard best practice in regulated retail credit risk. To keep project claims 100% accurate during reviews or thesis defenses, note what is **implemented today** versus **intentionally bounded by governance or enabled as a production ops extension**:

| Best-Practice Pillar | Why It Matters | Status in Repository | Exact Implementation & Governance Boundary |
|---|---|---|---|
| **1. Portfolio-level explainability** | Risk committees comprehend 6 concrete borrower personas far better than raw 234-feature vectors, complementing individual-level TreeSHAP in `/explain`. | **Implemented (100%)** | `src/analysis/segments.py` + `reports/segments_frozenv2.md` + Streamlit `"Portfolio Segments"` page (`app/segments_view.py`). |
| **2. Catching model calibration blind spots** | Global ECE (`0.0022`) can mask miscalibration in small high-risk niches. Checking `calib_gap` per unsupervised cluster exposes hidden model under/over-prediction. | **Implemented (100%)** | `describe_segments_and_audit()` surfaced that while `S1–S4, S6` are calibrated within `±0.25 pp`, **S5** (`0.33%`, chronic POS arrears) has `16.59%` default vs. `12.80%` mean PD (**`-3.79 pp` under-prediction**). |
| **3. Operational context for the `60.0%` `needs review` queue** | Two applicants at `~10%` PD (`needs review`) can be structurally opposite (`S1` first-time thin-file vs. `S6` recent late-instalment payer), informing human review playbooks. | **Portfolio analytics done; per-applicant auto-rules intentionally prohibited** | Report & Streamlit show band shares per persona (`50.5%` of `S1` vs `66.0%` of `S6` in `needs review`). Per Hard Rule 3 & EU AI Act governance, `/predict` and `/bank/*` do **not** attach segment IDs to individual decisions or trigger automated declines/limit cuts. |
| **4. Label-free portfolio drift monitoring** | True loan defaults take 12–24 months to mature, whereas unsupervised `pipeline.joblib` needs zero `target` labels and can detect incoming `S5`/`S6` application spikes immediately. | **Artifact & baseline saved; live streaming alert not wired** | `artifacts/segments/frozenv2/pipeline.joblib` (train-only fit) + baseline holdout shares in `reports/segments_frozenv2.json` are ready to score any unlabeled batch via `pipeline.predict(X_new)`; live FastAPI traffic logging / scheduled PSI alerting is a future MLOps step. |

---

## 6. Testing, Run Commands & Operational Gotchas

### 6.1 Test Progression & Verification

- **Raw `improvements` (`cb8f07c`) before `b03def9` test sync:** `226 passed, 2 failed, 1 skipped` (`test_bundle_v2.py` expected `"validated"`, while git-ignored `artifacts/models/xgb-frozenv2-20261202-c0b4bb4/metadata.json` on disk was already `"approved"` from `deployment` commit `b03def9`).
- **Baseline after syncing `test_bundle_v2.py` (`971c543`):** **`228 passed, 1 skipped`** (`0 failed`).
- **Final suite on `segments` (`af977ec`):** **`244 passed, 1 skipped`** (`0 failed`, including 16 new unit, contract, literal-deduplication, and Streamlit `AppTest` tests).
- **Frontend build (`bank-website/frontend`):** `npm run build` (`tsc --noEmit && vite build`) passes cleanly (`built in 1.53s`).
- **Live Streamlit runtime check:** Verified headlessly via `--server.enableAgentApi=true` (`POST /_stcore/agent/interact` switching to `"Portfolio Segments"` → `status: "ready"`, zero Streamlit deprecation warnings).

### 6.2 Commands to Run Everything Locally (Windows PowerShell)

```powershell
# 0. Run full test suite (ALWAYS unset DATABASE_URL so tests never touch live Supabase!)
Remove-Item Env:DATABASE_URL -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m pytest -q

# 1. Re-run segmentation CLI (optional — outputs already committed in reports/segments_frozenv2.*)
Remove-Item Env:DATABASE_URL -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m src.analysis.segments --tag frozenv2

# 2. Terminal 1 — FastAPI backend (:8000)
Remove-Item Env:DATABASE_URL -ErrorAction SilentlyContinue
$env:BUNDLE_DIR = "artifacts/models/xgb-frozenv2-20261202-c0b4bb4"
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# 3. Terminal 2 — Streamlit UI (:8501, includes 'Portfolio Segments' page)
$env:API_URL = "http://127.0.0.1:8000"
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py --server.port 8501

# 4. Terminal 3 — Demo Bank website (:5173, proxies /bank/* -> :8000)
cd bank-website/frontend
npm install   # first time only
npm run dev
```

### 6.3 Gotchas & Merge Notes for Next Engineer / Session

1. **Always use `.\.venv\Scripts\python.exe` (Python 3.13.9, `scikit-learn 1.9.1`), NOT system/Anaconda `python`:** Bare `python` on this machine resolves to `C:\Users\Kanan\anaconda3\python.exe` (`scikit-learn 1.7.2`), which fails unpickling `1.9.1` `ColumnTransformer` objects in `model.joblib`.
2. **Always unset `DATABASE_URL` locally:** If `DATABASE_URL` is present in the shell environment, `api/bank.py` connects to live Supabase Postgres instead of local `bank-website/db/bank.db`.
3. **Never duplicate `"unrisky"` / `"needs review"` / `"risky"` literals:** `tests/unit/test_band_labels.py::test_single_source_of_truth_no_duplicate_literals` scans `src/`, `app/`, `api/`, and `bank-website/frontend/src/*.ts*` and fails CI if those strings are hard-coded outside `src/evaluation/band_labels.py`.
4. **Merging `segments` with `improvements` / `deployment`:**
   - `segments` was cut from `improvements` (`cb8f07c`) and already includes the exact `tests/integration/test_bundle_v2.py` hunk from `deployment` (`b03def9`), so merging into either `improvements` or `deployment` is conflict-free.
   - Note that on `deployment` (`b03def9`), `bank-website/db/bank.db` already has the 114 `v2` columns migrated and `api/bank.py` places new applicant `sk_id_curr` IDs above the dataset max; merging `segments` into `deployment` combines those DB migrations with the new `risk_band_label` UI and portfolio segments cleanly.
5. **Pre-existing untracked/dirty files intentionally left untouched:** Unstaged edits in `presentation/index.html`, `presentation/js/data.js`, and untracked files `presentation/pitch-script-detailed.docx`, `bank-website/db/bank.db.bak-20261202`, `bank-website/db/migrate_supabase_v2.py`, `docs/prompts/antigravity-master-prompt.md`, and `reports/segments_methodology_and_importance.docx` were not staged or modified in git commits.

---

## Status Line (`CLAUDE.md` format)

**DONE:** `band_labels.py` single-source display labels (`unrisky` / `needs review` / `risky`) wired into Streamlit + `/bank/*` + `Result.tsx`; train-only `KMeans(k=6)` `Pipeline` + CLI (`src/analysis/segments.py`), fold-0 cluster-vs-supervised benchmark, proxy-bias audit, `reports/segments_frozenv2.{md,json}`, read-only Streamlit `"Portfolio Segments"` page, `README.md` & `improvement-log.md` updates, `.docx` brief, and this handoff / **FILES:** see Section 2.1 / **TESTS:** `228 passed, 1 skipped` baseline → **`244 passed, 1 skipped`** (`0 failed`) + `npm run build` green + Streamlit Agent API verified / **CONTRACTS:** core `/predict*`, `/explain`, `/model-info`, bundle, and `risk_policy.json` unchanged; `/bank/credit-check` & `/bank/apply` extended with `risk_band_label` + `band_labels` (user-approved Option A) / **BLOCKERS:** none / **HANDOFF:** `docs/agent-handoffs/segments-handoff-antigravity.md`.
