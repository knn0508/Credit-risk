# 05 → 01: Phase D2 + D5 — xgb-frozenv2-20261202-c0b4bb4 (holdout opened ONCE)

## Freeze (before holdout) — commit 4dbe41d
reports/frozen_d2_xgb-frozenv2-20261202-c0b4bb4.json: primary low_max 0.02655402578536204 / medium_max 0.19446223450040345 (Agent 01 decision);
secondary (old) 0.027420832207915028 / 0.191470512824765; calibrator Platt sha256 e28c1900…; model sha256 dabb79e1…. The runner asserts both hashes.
Nothing was changed after the holdout was opened.

## D2 run
`python -m src.evaluation.run_holdout_v2 artifacts/models/xgb-frozenv2-20261202-c0b4bb4 reports/frozen_d2_xgb-frozenv2-20261202-c0b4bb4.json reports/holdout_xgb-20261125-e5bb45f.json`
- Features from DuckDB v_holdout via src/evaluation/features_v2.py (same code path as training: xy_from_df → stateless add_ft → v2 columns → finish);
  asserts 61 503 rows, ids == split.json holdout_ids, no overlap with train_ids. The old run_holdout.py (v1 parquet) was not used.
- Code checked beforehand with `--dry-run-train 6000` (train rows only, output in scratch). The holdout run ran once and did not crash.
- The baseline was NOT re-run; its holdout json and subgroup md were read.

| holdout | candidate | baseline e5bb45f |
|---|---|---|
| ROC-AUC (95% CI) | 0.7946 (0.7882–0.8012) | 0.7900 (0.7832–0.7969) |
| PR-AUC | 0.2995 | 0.2904 |
| Brier (cal) | 0.06504 | 0.06549 |
| ECE (cal; raw) | 0.0022 (raw 0.0028) ✓ ≤0.005 | 0.0021 |
| Low / Medium / High share | 30.0 / 60.0 / 9.99% | 30.0 / 60.1 / 9.89% |
| Low / Medium / High default | 1.50 / 7.43 / 31.7% | 1.53 / 7.60 / 30.8% |
| High precision / recall | 0.317 / 0.392 | 0.308 / 0.377 |
Secondary thresholds on the candidate: 31.1 / 58.7 / 10.2% share; 1.54 / 7.45 / 31.5% default. Bands are monotone at both threshold sets.
Subgroup calibration: |gap| ≤ 0.017 for groups with n≥1000, the same level as the baseline.
Fairness: the age High-share spread widened 14.1 → 15.0 pp (<30: 17.8%, 60+: 2.8%). It tracks the default rates, with calibration |gap| ≤ 0.002 in every age group.
Education and family spreads are practically unchanged. Gender, region and occupation AUC spreads narrowed.
SHAP on a 5000-row holdout sample has the same top features and group shares as the train SHAP (v2 19.5%).

## D5
- reports/validation_report_* and model_card_* are final; the PENDING markers are removed.
- `scripts/approve_bundle.py artifacts/models/xgb-frozenv2-20261202-c0b4bb4` (no --approved-by) set validation_status=validated and calibrated=true.
  It also wrote risk_policy.json in the bundle (0.026554/0.194462, approved_provisional, business_approval pending); the script does this itself.
- The bundle is NOT approved. Approving it, changing configs/risk_policy.yaml or the live bundle, and switching serving are decisions for 01 or a human.
- Notes for 06: 3178 trees (latency about 3.5× the baseline). v2 columns must come from src/data/aggregate_v2.py.
  "No prior application" must be prevst cnt=0, not NaN.

## Files
src/evaluation/{features_v2.py, run_holdout_v2.py} (new); run_phase_d_oof.py now uses features_v2; proxy_audit.parse_audit_md; tests/evaluation/test_proxy_audit.py;
reports/{frozen_d2_*, holdout_*, subgroups_*_holdout.md, validation_report_*, model_card_*} for xgb-frozenv2-20261202-c0b4bb4.
