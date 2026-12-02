# Improvement run — summary (Agent 01, 2026-12-02)

Branch `improvements`. Full experiment table: `docs/improvement-log.md`. Decisions: 0005 (holdout reuse), 0006 (ensemble
bundle contract), 0007 (bureau annuity exclusion). All numbers below come from real runs; nothing marked "not run" was run.

## Result

| | Old baseline `xgb-20261125-e5bb45f` | New candidate `xgb-frozenv2-20261202-c0b4bb4` |
|---|---|---|
| Features | 242 | 354 (240 base + 114 v2 aggregates) |
| Trees | 900 | 3178 |
| OOF ROC-AUC / PR-AUC | 0.7869 / 0.2768 | 0.7911 / 0.2840 (5 seeds, std 0.0002) |
| Holdout ROC-AUC (95% CI) | 0.7900 (0.7832–0.7969) | 0.7946 (0.7882–0.8012) |
| Holdout PR-AUC | 0.2904 | 0.2995 |
| Holdout Brier / ECE | 0.06549 / 0.0021 | 0.06504 / 0.0022 |
| Bands Low/Medium/High share | 30.0 / 60.1 / 9.9% | 30.0 / 60.0 / 10.0% |
| Bands default rate | 1.53 / 7.60 / 30.8% | 1.50 / 7.43 / 31.7% |
| High precision / recall | 0.308 / 0.377 | 0.317 / 0.392 |
| Status | approved (technical) | validated, not approved |

Training device: NVIDIA GeForce RTX 4060 Laptop (8 GB), CUDA, xgboost 3.4.1, Python 3.13.9. Inference CPU-only; Docker
image (python:3.13-slim) vs CUDA reference max |diff| 6.3e-7.

Target: OOF ≥ 0.792 NOT reached (0.7911); holdout 0.7946. Holdout CIs overlap; no paired significance test was run.

## What worked (approx. OOF contribution)

| Change | dROC-AUC | dPR-AUC |
|---|---|---|
| Drop bureau annuity columns (drift, 0007) | −0.0002 | −0.0001 |
| v2 aggregates: windows `w_*` + trend + approved/refused + active/closed (02) | +0.0028 | +0.0041 |
| Optuna XGB on frozen set, 96 trials, GPU (04, trial41) | +0.0017 | +0.0035 |
| **Total vs old baseline** | **+0.0042** | **+0.0072** |

## What did not work (rejected, still logged)

- Optuna on the old 242-feature set (50 trials): +0.001 AUC, below the bar.
- Class weighting (`scale_pos_weight`): lower AUC, ECE 0.11–0.27.
- Monotone constraints on ext_source: no gain.
- 03's 6 candidate feature groups (ext_source interactions, ratios): max +0.0002.
- 03's 11 feature-removal groups: no gain (smaller models perform about the same).
- v2 groups alone: trend +0.00098, prevst −0.0001, bureauac +0.0005 (only useful together).
- Ensembles (XGB + LightGBM + CatBoost; average, nested weighted, nested stacking): best +0.0003 AUC / +0.0008 PR — rejected,
  single model kept. LightGBM tuning stopped at 22 trials, CatBoost at 4 trials (user decision).

## Open risks

- Holdout was opened before for the baseline (0005); opened once for this candidate after freezing thresholds (commit 4dbe41d).
- OOF optimism from the 96-trial search (mitigated by fixed-iteration multi-seed re-measure and the holdout).
- GPU results are not bit-exact; seed std ≈ 0.0002.
- Train/test drift: adversarial AUC 0.92 after removing bureau_balance and annuity columns; cause not isolated.
  "No previous application" share 5.35% train vs 1.94% test.
- Fairness: age High-share gap 14.1 → 15.0 pp on holdout (follows default rates, calibration within age ≤ 0.002) — needs
  business/legal review. Gender/region/occupation gaps narrowed.
- Thresholds (0.026554 / 0.194462) are hypotheses; no business approval; cost matrix is an assumption.
- Latency: /predict p50 178 → 236 ms, p95 199 → 305 ms (in-process, CPU, under load).
- Serving needs v2 columns: bank demo DB not migrated yet (script ready); Supabase not migrated; sample-*.json still v1.

## Not run / not checked

- Paired significance test old vs new on holdout.
- LightGBM / CatBoost fixed-iteration re-measure of their own tuned params beyond C1.
- Out-of-time validation (no timestamps in data).
- Real-browser UI check of Streamlit (AppTest only) and the bank website with the new bundle.

## Next steps

1. Approve the bundle (technical) and switch serving; migrate bank.db (and Supabase) with `bank-website/db/add_v2_columns.py`.
2. Regenerate `docs/data/sample-*.json` from v2 data; fix `bank.create_customer` id collision (max+1 hits real test ids).
3. More feature engineering (largest lever so far); business/legal review of age gap and thresholds.
