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
| B1-01 | 04 | B1 REFERENCE: v1 sütunları, annuity-siz (0007), DB mənbəyi, 240 feat, training.yaml params, 3 seed (42,1,2) | cuda | 0.7867 | 0.2767 | 0.0013 | reference | köhnə baseline 0.7869/0.2768 (242 feat, annuity daxil) → annuity çıxarmağın dəyəri ΔAUC -0.0002, ΔPR -0.0001 (seed 42: 0.7867/0.2769) |
| B1-02 | 04 | add_w_ (297 feat) vs B1 | cuda | 0.7886 | 0.2792 | 0.0012 | QƏBUL | 3 seed ortalama ΔAUC +0.0019, ΔPR +0.0025; ΔPR<0.003 amma AUC meyarı ödənir |
| B1-03 | 04 | add_trend_ (249 feat) vs B1 | cuda | 0.7877 | 0.2782 | 0.0011 | rədd | 3 seed ortalama ΔAUC +0.0010, ΔPR +0.0016; ΔAUC 0.00098 həddin altında, PR +0.0016<0.003 |
| B1-04 | 04 | add_prevst_ (265 feat) vs B1 | cuda | 0.7867 | 0.2762 | 0.0011 | rədd | 1 seed ortalama ΔAUC -0.0001, ΔPR -0.0007 (seed 42; re-measure hədlərinə (+0.0007/+0.002) çatmadı) |
| B1-05 | 04 | add_bureauac_ (263 feat) vs B1 | cuda | 0.7873 | 0.2766 | 0.0008 | rədd | 1 seed ortalama ΔAUC +0.0005, ΔPR -0.0003 (seed 42; re-measure hədlərinə (+0.0007/+0.002) çatmadı) |
| B1-06 | 04 | add_v2_all (354 feat) vs B1 | cuda | 0.7895 | 0.2807 | 0.0008 | QƏBUL | 3 seed ortalama ΔAUC +0.0028, ΔPR +0.0041 |
| B1-07 | 04 | cand_ext_weighted (243 feat) vs B1 | cuda | 0.7869 | 0.2776 | 0.0013 | rədd | 1 seed ortalama ΔAUC +0.0001, ΔPR +0.0007 (seed 42; re-measure hədlərinə (+0.0007/+0.002) çatmadı) |
| B1-08 | 04 | cand_ext_x_age (242 feat) vs B1 | cuda | 0.7868 | 0.2775 | 0.0016 | rədd | 1 seed ortalama ΔAUC +0.0001, ΔPR +0.0006 (seed 42; re-measure hədlərinə (+0.0007/+0.002) çatmadı) |
| B1-09 | 04 | cand_ext_x_tenure (242 feat) vs B1 | cuda | 0.7870 | 0.2775 | 0.0012 | rədd | 1 seed ortalama ΔAUC +0.0002, ΔPR +0.0006 (seed 42; re-measure hədlərinə (+0.0007/+0.002) çatmadı) |
| B1-10 | 04 | cand_ext_x_annuity (243 feat) vs B1 | cuda | 0.7868 | 0.2762 | 0.0012 | rədd | 1 seed ortalama ΔAUC +0.0000, ΔPR -0.0007 (seed 42; re-measure hədlərinə (+0.0007/+0.002) çatmadı) |
| B1-11 | 04 | cand_extra_ratios (246 feat) vs B1 | cuda | 0.7868 | 0.2764 | 0.0015 | rədd | 1 seed ortalama ΔAUC +0.0000, ΔPR -0.0005 (seed 42; re-measure hədlərinə (+0.0007/+0.002) çatmadı) |
| B1-12 | 04 | cand_add_all (256 feat) vs B1 | cuda | 0.7864 | 0.2762 | 0.0012 | rədd | 1 seed ortalama ΔAUC -0.0003, ΔPR -0.0007 (seed 42; re-measure hədlərinə (+0.0007/+0.002) çatmadı) |
| B1-13 | 04 | drop_docs_keep_3 (221 feat) vs B1 | cuda | 0.7864 | 0.2768 | 0.0012 | rədd | 1 seed ortalama ΔAUC -0.0003, ΔPR -0.0001 (seed 42; re-measure hədlərinə (+0.0007/+0.002) çatmadı) |
| B1-14 | 04 | drop_housing_mode_medi (212 feat) vs B1 | cuda | 0.7872 | 0.2771 | 0.0012 | rədd | 1 seed ortalama ΔAUC +0.0004, ΔPR +0.0002 (seed 42; re-measure hədlərinə (+0.0007/+0.002) çatmadı) |
| B1-15 | 04 | drop_housing_medi (226 feat) vs B1 | cuda | 0.7872 | 0.2760 | 0.0012 | rədd | 1 seed ortalama ΔAUC +0.0004, ΔPR -0.0009 (seed 42; re-measure hədlərinə (+0.0007/+0.002) çatmadı) |
| B1-16 | 04 | drop_raw_days_dups (236 feat) vs B1 | cuda | 0.7866 | 0.2759 | 0.0016 | rədd | 1 seed ortalama ΔAUC -0.0002, ΔPR -0.0010 (seed 42; re-measure hədlərinə (+0.0007/+0.002) çatmadı) |
| B1-17 | 04 | drop_ext_min_prod (238 feat) vs B1 | cuda | 0.7868 | 0.2768 | 0.0010 | rədd | 1 seed ortalama ΔAUC +0.0000, ΔPR -0.0001 (seed 42; re-measure hədlərinə (+0.0007/+0.002) çatmadı) |
| B1-18 | 04 | drop_zero_gain (211 feat) vs B1 | cuda | 0.7865 | 0.2769 | 0.0007 | rədd | 1 seed ortalama ΔAUC -0.0002, ΔPR +0.0000 (seed 42; re-measure hədlərinə (+0.0007/+0.002) çatmadı) |
| B1-19 | 04 | drop_bottom10pct_gain (216 feat) vs B1 | cuda | 0.7865 | 0.2755 | 0.0012 | rədd | 1 seed ortalama ΔAUC -0.0003, ΔPR -0.0014 (seed 42; re-measure hədlərinə (+0.0007/+0.002) çatmadı) |
| B1-20 | 04 | drop_bottom25pct_gain (180 feat) vs B1 | cuda | 0.7866 | 0.2764 | 0.0010 | rədd | 1 seed ortalama ΔAUC -0.0002, ΔPR -0.0005 (seed 42; re-measure hədlərinə (+0.0007/+0.002) çatmadı) |
| B1-21 | 04 | drop_bottom40pct_gain (143 feat) vs B1 | cuda | 0.7872 | 0.2770 | 0.0015 | rədd | 1 seed ortalama ΔAUC +0.0005, ΔPR +0.0001 (seed 42; re-measure hədlərinə (+0.0007/+0.002) çatmadı) |
| B1-22 | 04 | drop_corr099_lowgain (207 feat) vs B1 | cuda | 0.7869 | 0.2770 | 0.0011 | rədd | 1 seed ortalama ΔAUC +0.0001, ΔPR +0.0001 (seed 42; re-measure hədlərinə (+0.0007/+0.002) çatmadı) |
| B1-23 | 04 | drop_corr095_lowgain (180 feat) vs B1 | cuda | 0.7868 | 0.2767 | 0.0009 | rədd | 1 seed ortalama ΔAUC +0.0000, ΔPR -0.0002 (seed 42; re-measure hədlərinə (+0.0007/+0.002) çatmadı) |
| B1-24 | 04 | add_w_trend (306 feat) vs B1 | cuda | 0.7885 | 0.2794 | 0.0012 | QƏBUL | 3 seed ortalama ΔAUC +0.0018, ΔPR +0.0027 |
| B2-00 | 04 | Optuna xgb-b2-frozen-v2 (frozen 354 feat, DB, ES inner 10%, depth 4-8, enqueue A4 trial48): 100 hədəf, 4 h timeout ilə 96 trial (70 complete/26 pruned/0 fail) | cuda | 0.7902 (ES, trial41) | 0.2827 | 0.0007 | info | trial48 (enqueue) ES 0.7892; plato ~0.7901 |
| B2-01 | 04 | control: frozen set + training.yaml params, 900 ağac, seeds 42/1/2/3 | cuda | 0.78944±0.00014 | 0.28055±0.00070 | - | reference | B2 müqayisə bazası |
| B2-02 | 04 | trial41 sabit n_est=3178 (ES yox), 4 seed vs control | cuda | 0.79110±0.00021 | 0.28404±0.00026 | - | QƏBUL | ΔAUC +0.00166, ΔPR +0.00350 (hər iki meyar ödənir, seed std-dən çox böyük) |
| B2-03 | 04 | trial80 sabit n_est=3454 (ES yox), 4 seed vs control | cuda | 0.79079±0.00009 | 0.28390±0.00037 | - | QƏBUL | ΔAUC +0.00135, ΔPR +0.00336 (hər iki meyar ödənir, seed std-dən çox böyük) |
| B2-04 | 04 | trial85 sabit n_est=3172 (ES yox), 4 seed vs control | cuda | 0.79099±0.00010 | 0.28397±0.00050 | - | QƏBUL | ΔAUC +0.00154, ΔPR +0.00343 (hər iki meyar ödənir, seed std-dən çox böyük) |
| A7-01 | 04 | LightGBM Optuna lgbm-a7-frozen-v2 (CPU n_jobs 6, frozen 354 feat, ES inner 10%), 30 hədəf | cpu | 0.78975 (ES, trial21) | 0.28223 | - | stopped by decision | 22 trialda dayandırıldı (18 complete/4 pruned; plato ~0.7897); trial ~365-610 s; re-measure işlənmədi (not run). Ən yaxşı trial21: num_leaves 22, lr 0.0132, min_child_samples 62, colsample 0.518, subsample 0.82, reg_lambda 8.40, reg_alpha 3.35, min_split_gain 0.53 |
| A7-02 | 04 | CatBoost GPU Optuna catboost-a7-frozen-v2 (gpu_ram_part 0.6, border_count 128), 30→15 hədəf | cuda | 0.78585 (ES, trial3) | 0.27986 | - | stopped by decision | 4 complete trialda dayandırıldı (30-dan 15-ə endirilmişdi; bir neçə dəfə yenidən başladılıb/dayandırılıb, study eyni DB-də davam edib); GPU mem ~6.0-6.4 GB; re-measure not run |
| B2-05 | 04 | XGB B2 ayrıca təkrar re-measure | cuda | - | - | - | cancelled by decision | eyni re-measure artıq B2 job-unun içində icra olunub (B2-01..04) |
| C1-01 | 04 | komponent XGB tuned (B2 trial41, 3178 ağac), frozen 354, sabit iterasiya, 5 seed | cuda | 0.79108±0.00019 | 0.28403±0.00023 | - | best single | seed-ortalama OOF |
| C1-02 | 04 | komponent LightGBM (a7 trial21, 2266 ağac, CPU), frozen 354, sabit iterasiya, 5 seed | cpu | 0.79076±0.00007 | 0.28352±0.00021 | - | component | seed-ortalama OOF |
| C1-03 | 04 | komponent CatBoost default (800 it, study <5 complete), frozen 354, sabit iterasiya, 5 seed | cuda | 0.78464±0.00012 | 0.27787±0.00051 | - | component | seed-ortalama OOF |
| C1-04 | 04 | komponent XGB control (training.yaml params), frozen 354, sabit iterasiya, 5 seed | cuda | 0.78938±0.00019 | 0.28048±0.00062 | - | component | seed-ortalama OOF |
| C1-05 | 04 | blend average (xgb_tuned+lgbm+catboost; raw prob; nested over folds) | mixed | 0.79070±0.00005 | 0.28483±0.00027 | - | rədd | vs tuned XGB ΔAUC -0.00037, ΔPR +0.00080 (meyar +0.001/+0.003 ödənmir) → tək model qalib |
| C1-06 | 04 | blend weighted (xgb_tuned+lgbm+catboost; raw prob; nested over folds) | mixed | 0.79139±0.00010 | 0.28469±0.00018 | - | rədd | vs tuned XGB ΔAUC +0.00031, ΔPR +0.00066 (meyar +0.001/+0.003 ödənmir) → tək model qalib |
| C1-07 | 04 | blend stack (xgb_tuned+lgbm+catboost; raw prob; nested over folds) | mixed | 0.79138±0.00010 | 0.28482±0.00020 | - | rədd | vs tuned XGB ΔAUC +0.00030, ΔPR +0.00079 (meyar +0.001/+0.003 ödənmir) → tək model qalib |
| C2-01 | 04 | namizəd bundle xgb-frozenv2-20261202-c0b4bb4 (tək tuned XGB, unvalidated), CPU yüklə/proqnoz yoxlanıb (max diff 1.5e-6) | cuda→cpu | 0.79112 (seed 42 OOF) | 0.28429 | - | 05-ə təhvil | holdout açılmayıb |
| SEG-01 | 05 | portfolio segments (yalnız təsviri KMeans k=6, train-fit Pipeline: >50% null drop, skew>2 log1p, median+StandardScaler; code_gender xaric) + display labels (unrisky / needs review / risky) | cpu | 0.5396 (k=6 fold0; k=2 0.5072, k=20 0.6042 vs sup fold0 0.7906) | 0.0924 (k=6 fold0 vs sup 0.2793) | - | info (analysis-only) | 20k train silhouette: k=4 0.0911, k=6 0.0697 (seçildi: 5 əsas seqment, max pay 42.2%), k=8 0.0383, k=10 0.0289; segments describe, calibrated PD decides (reports/segments_frozenv2.md) |
