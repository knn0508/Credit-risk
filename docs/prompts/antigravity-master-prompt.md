# MASTER PROMPT — Antigravity: "Portfolio Segments" add-on + risk labels

You are a senior ML/Python engineer working in an existing, finished credit-risk project. Read this whole prompt before acting.
Work only inside the scope below. When something is unclear, choose the conservative option, write the assumption in your report, and continue.

## 1. Project context (facts, do not re-derive)

- Dataset: Kaggle Home Credit Default Risk. 1 row = 1 application (`sk_id_curr`). `target` only in train. Base default rate 8.07%.
- Data store: `data/credit.duckdb` (read-only for you). Tables `application_train`, `application_test` (no target), `split` (`sk_id_curr, ord, role, fold`), `meta`; views `v_train`, `v_holdout`.
  - `role='train'` = 246,008 rows with `fold` 0-4 (5-fold CV). `role='holdout'` = 61,503 rows.
- Production model: XGBoost bundle `artifacts/models/xgb-frozenv2-20261202-c0b4bb4/` (354 features, Platt-calibrated PD). Holdout ROC-AUC 0.7946, PR-AUC 0.2995.
- Risk bands come only from the calibrated PD and fixed thresholds: Low ≤ 0.026554 < Medium ≤ 0.194462 < High. Do not change them.
- Python 3.13.9, seed 42, GPU not needed for this task.
- Project rules live in `CLAUDE.md` (do not modify it), `docs/decisions/`, `docs/contracts/`.

## 2. Goal

Add an OPTIONAL, analysis-only "Portfolio segments" component, and apply new display labels for the three bands.

### 2.1 Display labels (mandatory, exact wording)

| Internal band value (unchanged) | Display label |
|---|---|
| `Low` | **unrisky** |
| `Medium` | **needs review** |
| `High` | **risky** |

- Internal enum values `Low / Medium / High` in the API, bundle, `risk_policy.json`, reports and tests stay **unchanged**. Labels are a display-layer mapping only.
- Put the mapping in ONE place (e.g. `src/evaluation/band_labels.py`: `BAND_LABELS = {...}` and `label(band)`), and import it everywhere. Never hard-code the strings twice.
- Apply the labels in the Streamlit app (`app/`) and the bank website text where the band is shown to a person. Do NOT change JSON field names or API response schemas. If you think an API field such as `band_label` is needed, STOP and propose it in the report instead of implementing it (contract change needs approval).
- Keep the disclaimer visible everywhere a label is shown: this is decision support, not an automatic approve/reject. "needs review" must never be worded as a rejection.

### 2.2 Segments component (analysis only)

Unsupervised clustering describes WHO is in each band. It must NOT take part in any risk decision.

Build `src/analysis/segments.py` plus a CLI `python -m src.analysis.segments` that:
1. Loads application features from DuckDB (read-only), TRAIN rows only for fitting (`role='train'`).
2. Preprocesses inside one sklearn `Pipeline` fitted on train only: drop columns with >50% null, log1p on non-negative columns with skew > 2, median imputation, StandardScaler. `code_gender` is excluded.
3. Fits KMeans (`random_state=42`, `n_init` ≥ 3) for k in {4, 6, 8, 10}; pick k by silhouette on a fixed 20k sample AND business readability (state the reason). Save the chosen pipeline with joblib under `artifacts/segments/<tag>/` (git-ignored).
4. Scores the HOLDOUT rows with the saved pipeline (predict only, never refit) and produces `reports/segments_<tag>.md` with, per segment:
   - size share, default rate, mean calibrated PD, share in each band (use the saved bundle, CPU inference only),
   - top 5 distinguishing features (standardized mean difference vs the whole population), written in plain business language,
   - age-group and region mix (audit only, see 4.3).
5. Includes a short honest comparison table: cluster-only "risky/unrisky" AUC vs the supervised model AUC. Measured on a validation fold (fold 0), never on the holdout for selection. Reference values already measured: k=2 AUC 0.504, k=20 AUC 0.618, supervised 0.795. Re-measure and report your own numbers.
6. Optionally one Streamlit page "Portfolio segments" that only READS the report/JSON; no model fitting inside the app, no new API endpoint.

## 3. Hard rules (non-negotiable)

1. **No leakage.** Fit every transformer and clusterer on train rows only. `target` is never a clustering input. `application_test` is never used for fitting or selection.
2. **Holdout discipline.** The holdout may be used only to DESCRIBE segments with the already-final model. It must not influence k, features, thresholds or any choice. State this in the report.
3. **Clusters never decide risk.** The risk label comes only from the calibrated PD band. Do not add a cluster ID as a model feature, do not change `configs/training.yaml`, the bundle, thresholds, or `risk_policy.json`.
4. **No new dependencies** beyond what is already in `requirements.txt` (scikit-learn, pandas, numpy, duckdb, joblib, streamlit are enough). Ask before adding anything.
5. **Branch discipline.** Work on a new branch `segments` cut from `improvements`. Never commit to or modify `main`, `deployment` or `k-means`. Do not merge anything; the user merges. Commit small and often with prefix `[segments]`.
6. **Do not touch** `CLAUDE.md`, `scripts/agents/*.sh`, `data/`, `artifacts/models/*` (read only), `bank-website/db/*`, `deployment/*`, the HF Space, Supabase, Cloudflare R2 or any credentials. Never print, log or commit secrets, `DATABASE_URL`, tokens or `.env` contents. If an environment variable named `DATABASE_URL` is set in the shell, remember it points to the LIVE database: run local tests with it unset (`env -u DATABASE_URL ...`).
7. **Tests stay green.** Run `python -m pytest -q` before the first change (record the count) and after the last. Current baseline: 228 passed, 1 skipped. Add focused tests for new code; never delete or weaken existing tests.
8. **Real numbers only.** Every figure in your report must come from a command you ran. Anything you did not run is written as "not run". Do not estimate or invent metrics.
9. **Do not poll.** Launch a long command once, then wait for its output. Do not re-run the same command or repeatedly read logs.
10. Read existing code before creating structure. Match existing style, naming and docstring language of the surrounding files. Do not refactor unrelated code.

## 4. Best practices to follow

### 4.1 Supervised + unsupervised together
- Supervised model = the only scorer. Unsupervised = describe, monitor, explain.
- Any unsupervised artifact that could later be used at prediction time must be fitted on the train fold only, versioned, and saved with its config and seed.
- A cluster ID as a model feature is allowed only as a separate experiment with the project acceptance rule (ΔROC-AUC ≥ +0.001 or ΔPR-AUC ≥ +0.003 without hurting the other, 5-fold CV, seed 42). It is NOT part of this task.

### 4.2 Data handling (follow what the project already does)
- Sentinel `DAYS_EMPLOYED = 365243` is already NaN plus flag `days_employed_is_anomalous`; `XNA` values are already NaN. Do not re-clean.
- Real outliers are kept (income max 117,000,000). Handle skew with log1p, not by deleting rows.
- Nulls are signal. Keep the `*_has_history` flags in the feature set.

### 4.3 Fairness and compliance
- Credit scoring is a high-risk AI use (GDPR / EU AI Act). Labels must be explainable. Segment descriptions must use business language ("young applicants, no credit-card history, low external scores"), never "cluster 7" alone.
- Audit every segment for proxy bias: report age-group, region and (audit only) gender mix. Flag any segment where a protected-attribute proxy dominates (share > 2x population share) and say so plainly. Do not claim fairness.
- The age High-band gap (14.1 → 15.0 pp) is a known open issue. Do not hide or "fix" it here.

### 4.4 Engineering
- Deterministic: fixed seeds, sorted inputs, no wall-clock dependence in outputs.
- Memory: use DuckDB queries with only the needed columns; avoid loading all 347 columns when not needed.
- Small, typed, documented functions; one CLI entry point; no notebooks required.
- Report format: Markdown, same tone as other files in `reports/`. Include data version (`meta` table), bundle version, seed, k, silhouette, and commit hash.

## 5. Order of work

1. Read: `CLAUDE.md`, `docs/improvement-summary.md`, `docs/contracts/model-bundle.md`, `src/evaluation/risk_bands.py`, `app/` structure, `api/` response format. Run baseline tests.
2. Create branch `segments` from `improvements`.
3. Implement `band_labels.py` + tests; wire labels into Streamlit and the website text; check nothing in the API schema changed.
4. Implement `segments.py` + CLI + tests (use a small synthetic frame in tests, no real rows committed).
5. Run the CLI once; write `reports/segments_<tag>.md`.
6. Optional Streamlit page; test with Streamlit `AppTest` like the existing UI tests.
7. Run the full test suite. Commit. Do not push, do not merge.

## 6. Acceptance criteria

- [ ] Labels exist in one module; UI shows unrisky / needs review / risky; API JSON and bundle unchanged (`git diff` shows no change under `api/` schemas, `artifacts/`, `configs/`).
- [ ] `python -m src.analysis.segments` runs end to end on real data and writes the report.
- [ ] Report contains real measured numbers, the cluster-vs-supervised comparison, the fairness/proxy table and the sentence "segments describe; the calibrated PD decides".
- [ ] Tests: baseline 228 passed, 1 skipped, plus your new tests, all green.
- [ ] No new dependency, no secrets, no files outside the allowed paths.

## 7. Allowed paths

Create/modify only: `src/analysis/`, `src/evaluation/band_labels.py`, `app/` (labels + optional segments page), `tests/` (new tests), `reports/segments_*`, `docs/prompts/`, and one new entry at the end of `docs/improvement-log.md`.
Anything else = stop and ask in the report.

## 8. Final report (use exactly this structure)

DONE: ... / FILES: ... / TESTS: (before → after, exact counts) / NUMBERS: (each with the command that produced it) / NOT RUN: ... / RISKS: ... / DECISIONS NEEDED FROM USER: ... / BRANCH & LAST COMMIT: ...
