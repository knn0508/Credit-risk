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
| A4-00 | 04 | Optuna sanity xgb-a4-sanity-v1: 50 trial (36 complete/14 pruned), early stopping inner 10% | cuda | 0.7869 (ən yaxşı, trial32, ES rejimi) | 0.2770 | 0.0003 | info | ES rejimi 90% data ilə öyrənir; baseline-a bərabər |
| A4-01 | 04 | top-3 (trial32/48/43) sabit n_est, 4 seed (42,1,2,3) vs baseline (900 ağac) | cuda | 0.78744/0.78757/0.78754 vs baseline 0.78657 | 0.27811/0.27813/0.27800 vs 0.27665 | seed std 0.0001-0.0003 | sərhəddə, qəbul yox | ΔAUC +0.00087/+0.00099/+0.00097 (12/12 cüt müsbət, seed std-dən böyük), lakin <+0.001; ΔPR +0.0014..0.0015 <+0.003. B2-yə başlanğıc (trial48) |
| A5-00 | 04 | imbalance: none (control) | cuda | 0.7869 | 0.2768 | 0.0010 | baseline | Brier 0.0661, ECE 0.0023 |
| A5-01 | 04 | scale_pos_weight=sqrt(neg/pos)=3.38 | cuda | 0.7859 | 0.2753 | 0.0016 | rədd | AUC/PR pisləşdi; Brier 0.0832, ECE 0.1064 (kalibrasiya pozuldu) |
| A5-02 | 04 | scale_pos_weight=neg/pos=11.4 | cuda | 0.7846 | 0.2751 | 0.0006 | rədd | AUC/PR pisləşdi; Brier 0.1624, ECE 0.2726. SMOTE icra edilmədi (lazım deyil: weighting faydasız) |
| A6-00 | 04 | monotone ext_source_1..3 = -1 (işarə train-də Spearman -0.15..-0.17, decillər monoton azalan) | cuda | 0.7871 | 0.2763 | 0.0016 | rədd (təsir yox) | ΔAUC +0.0002, ΔPR -0.0005: hədlərə çatmır; yalnız izah/stabillik məqsədi ilə opsional |
| A6-01 | 04 | monotone ext_source_1..3 + ft_ext_source_mean/min/prod | cuda | 0.7861 | 0.2754 | 0.0010 | rədd | ΔAUC -0.0008, ΔPR -0.0014. ft_ext_source_prod yuxarı (10-cu) decildə default rate artır (0.0452>0.0383): işarə qeyri-monoton, məhdudiyyət əsassız |
