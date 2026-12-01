# Improvement log
Protokol: seed 42, 80/20 split, 5-fold, device cuda (açıq). Qəbul: ΔROC-AUC ≥ +0.001 və ya ΔPR-AUC ≥ +0.003, digəri pisləşmədən.

## Mühit (Phase 0, 2026-12-01)
- GPU: NVIDIA GeForce RTX 4060 Laptop (8188 MiB), driver 621.14, CUDA 13.5. XGBoost GPU fit OK, CatBoost GPU fit OK.
- Kitabxanalar: xgboost 3.4.1, catboost 1.2.10, lightgbm 4.7.0, sklearn 1.9.1, python 3.13.9 (README 3.12 deyir).
- Testlər: 141 passed (89 s). (Prompt 139 deyirdi.)
- optuna venv-də YOXDUR; requirements.txt-ə əlavə edildi, quraşdırma lazımdır.
- Aktiv bundle: xgb-20261125-e5bb45f (approved; metrikalar a9b6c81 ilə eyni, device cuda). a9b6c81 artifacts-də yoxdur.

## Təcrübələr
| ID | agent | dəyişiklik | device | OOF AUC | OOF PR | fold std | qərar | səbəb |
|----|-------|-----------|--------|---------|--------|----------|-------|-------|
| B0 | 04 | baseline repro (training.yaml, 242 feat) | cuda | 0.7869 | 0.2768 | 0.001 | benchmark | fərq 0 vs 0.7869/0.2768; 47 s |

## Qeydlər (user qərarları, 2026-12-01)
- Versiyalar: optuna 5.1.0, xgboost 3.4.1, catboost 1.2.10, lightgbm 4.7.0, scikit-learn 1.9.1, python 3.13.9. Optuna yalnız training (deployment/requirements.txt-ə DÜŞMÜR); study SQLite.
- Baseline bundle: xgb-20261125-e5bb45f (live, approved; reports/ a9b6c81 adını daşıyır, metrikalar eyni). Test baseline: 141 passed.
- Phase A dəyişikliyi: A4 = 40–60 trial sanity (cari feature set). 100–200 trial axtarış B2-yə (feature set donandan sonra). A7 (CatBoost/LGBM tuning) Phase C-dən əvvələ təxirə.
- Gate-lər: A-dan sonra, B-dən sonra, D2 (holdout) qabağı sərt gate. `improvements` main/k-means-ə merge OLUNMUR.
- GPU: bir anda tək job; yalnız 04. Trial-da del model+gc.collect(); CUDA OOM = failed trial. CatBoost gpu_ram_part≈0.6.
