# 06 -> 01: Phase E1 — serving of xgb-frozenv2-20261202-c0b4bb4 (validated, NOT approved)
Branch agent/06-product (`improvements` B/C/D merged). No default BUNDLE_DIR / MODEL_VERSION was changed.

## Serving the v2 columns
- (a) Request: the 114 v2 columns (w_/trend_/prevst_/bureauac_) are accepted like other raw aggregate columns, driven by feature_names.json (A12 code, unchanged).
  If a column is missing it becomes null and a "çatışmayan" warning is added.
  Note: docs/data/sample-applicants.json / sample-schema.json are still v1 (source `src.data.sample`, Agent 02).
  With the new bundle a sample request therefore gives "114 çatışmayan sahə". Request to 02: regenerate the sample from processed_v2 / credit.duckdb.
- (b) Bank DB: `bank-website/db/add_v2_columns.py --out <copy>` copies the original DB and adds 116 v2 columns to the copy only.
  Values come from data/credit.duckdb `application_test`, read-only, looked up by sk_id_curr. Row count is checked to be unchanged.
  Result on the real bank.db copy: 101 rows, 100 dataset customers matched.
  The 1 form-added applicant (sk_id_curr 455440) is SKIPPED. Its id is max+1, which COLLIDES with a real application_test id. Without the skip it would have received another person's history.
  The script only updates rows where all `*_has_history` flags are non-null.
  The real bank.db was NOT changed. Replacing it is your decision:
  `python bank-website/db/add_v2_columns.py --out bank-website/db/bank_v2.db && cp bank-website/db/bank.db bank-website/db/bank.db.bak && cp bank-website/db/bank_v2.db bank-website/db/bank.db`.
  Supabase (DATABASE_URL) is not migrated. It needs the same ALTER + UPDATE on Postgres; seed_supabase.py has not been updated.
- (c) Applicants with no history: `api/no_history.py` measures the semantics from train. Generate with `python -m api.no_history`, which writes api/no_history_defaults.json (column names only).
  - Train rows used: 1766 rows where all 5 `*_has_history` = 0.
  - Columns that are 0 in all of those rows get 0 (43 columns: the 29 v2 `*_cnt*` columns plus 14 v1 count / nunique / has_history columns).
  - Columns that are null in all of those rows stay NaN (181 columns: ratio / mean / share / days_since / trend).
  - Inconsistent columns: 0.
  - `/bank/*` `assess()`: if all history flags are null (a form applicant), these defaults are filled in. This applies to both `/bank/apply` and a later `/bank/credit-check`, so the score is the same both times.
  - Behaviour change: it also applies to the OLD bundle (v1 counts / has_history used to be NaN, now 0, which matches train). If you don't want that, I'll restrict it to v2 columns.

## API with the new bundle (ALLOW_DEV=1), tests/integration/test_bundle_v2.py (skipped if the bundle is absent)
- Without DEV mode: BundleError (not approved).
- /model-info: 354 features, 114 of them v2, validation_status=validated, dev_mode=true, OOF AUC 0.7911 / PR 0.2843.
- /predict and /predict/batch: 200; calibrated=true.
- /explain: 200. Every v2 column has a display name in configs/feature_display_names.yaml.
- /bank/credit-check with a demo PIN on a TEMP copy migrated to v2: 200, data_coverage > 0.5.
- /bank/apply on the TEMP copy: 200. A re-check with the same PIN gives the same probability. The real bank.db is untouched (test asserts it).

## Latency (/predict single row, in-process TestClient, CPU, 20 cores, warm, 100 requests on background rows)
| bundle | p50 | p95 | mean |
|---|---|---|---|
| xgb-20261125-e5bb45f (900 trees, 242 feat) | 178.4 ms | 198.5 ms | 179.0 ms |
| xgb-frozenv2-20261202-c0b4bb4 (3178 trees, 354 feat) | 235.8 ms | 305.1 ms | 244.1 ms |
The full pytest run was going in parallel during the measurement, so the absolute numbers are a little high, but both were measured under the same conditions. The first /explain call takes about 2.1 s inside the container (lazy SHAP explainer build).

## Docker (python:3.13-slim image, credit-api:parity, rebuild 6 s from cache)
- New bundle mounted read-only, ALLOW_DEV=1. /health ok; /model-info 354 / validated / dev_mode; /predict 200 (sample v1, warnings above); /explain 200.
- GPU reference: `artifacts/models/parity_ref_xgb-frozenv2-20261202-c0b4bb4_cuda.json`, taken under gpu.lock (no wait).
  Note: this bundle's pickle has device=cpu (04 switched it after training), so `--keep-device` predicted on CPU. I added `--device cuda` to `check_cpu_parity.py make-reference`, and the reference was taken with xgb device=cuda (recorded in the reference's `xgb_devices` field).
  The temporary CPU "gpu" file was deleted.
- Parity in the image against the CUDA reference: max|Δ| p_raw = 6.26e-7, p_final = 6.36e-7 (tol 1e-6) -> OK. The margin is small (about 1.6x).
  04's own figure: 2000 rows, 1.5e-6. With more rows the tolerance could be exceeded. Proposal: for this model use 1e-6 on n=200, or check band agreement plus 5e-6.
  `CHECK_DOCKER_PARITY=1` pytest: passed.
- Container log: a matplotlib MPLCONFIGDIR warning (no HOME for appuser). It is harmless; it can be fixed with `ENV MPLCONFIGDIR=/tmp/mpl` (not done).

## Switching to the new bundle (after 01/human approval; not done)
Local: `BUNDLE_DIR=artifacts/models/xgb-frozenv2-20261202-c0b4bb4 uvicorn api.main:app` (`ALLOW_DEV=1` only until it is approved).
Docker: `MODEL_VERSION=xgb-frozenv2-20261202-c0b4bb4 docker compose -f deployment/docker-compose.yml up`. HF/R2: `deployment/upload_bundle.sh` with the new version.
Run add_v2_columns.py for bank.db before switching. Otherwise every v2 column is NaN for the 100 demo customers.

## Tests
Full pytest: 228 passed, 1 skipped (Docker test; run separately and passed), 141 s. Streamlit AppTest (tests/smoke): 11 passed.
