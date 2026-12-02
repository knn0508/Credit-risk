# 04 → 01: Phase A (A4/A5/A6) nəticələri
Branch agent/04-modeling. Protokol: seed 42, mövcud 80/20 split, 5-fold CV yalnız train hissəsində (246 008 sətir, 242 feature). Holdout/test istifadə olunmayıb. `--save` yoxdur; mövcud bundle-lara toxunulmayıb.

## GPU / mühit
RTX 4060 Laptop, xgboost 3.4.1, optuna 5.1.0. Hər run booster.device=cuda:0 yoxlanıb (cuda deyilsə run INVALID). GPU util orta 27-53%, max 95% (CPU-da DMatrix hazırlığı), temp max ~64 C, SM clock 2640 MHz maksimum — termal throttling müşahidə olunmadı. OOM: yox (mem max ~1.6 GB). A4 50 trial ≈ 70 dəq (trial ~60-105 s).

## A4 Optuna (xgb-a4-sanity-v1)
Kod: `src/models/tune_optuna.py` (CLI: --n-trials --timeout --study-name --storage --device --config --drop --remeasure-top --seeds). Study: artifacts/optuna/xgb-a4-sanity-v1.db (SQLite, resumable), summary JSON eyni qovluqda. TPE seed 42, MedianPruner, n_jobs=1. Early stopping (100 raund, max 4000) yalnız fold-train-in daxili 10% hissəsində; OrdinalEncoder fold-train-də fit.
50 trial: 36 complete, 14 pruned, 0 failed. Ən yaxşı ES-OOF AUC 0.7869 (trial32) = baseline; ES rejimi datanın 90%-i ilə öyrəndiyi üçün birbaşa müqayisə deyil. Buna görə top-3 baseline ilə eyni protokolla (sabit n_estimators=ort. best_iter*1.1, early stopping yox) 4 seed-də yenidən ölçüldü:

| config | AUC mean±std | PR mean±std | ΔAUC | ΔPR | n_est |
|---|---|---|---|---|---|
| baseline (900 ağac) | 0.78657±0.00033 | 0.27665±0.00038 | - | - | 900 |
| trial32 | 0.78744±0.00015 | 0.27811±0.00037 | +0.00087 | +0.00146 | 1773 |
| trial48 | 0.78757±0.00015 | 0.27813±0.00049 | +0.00099 | +0.00149 | 1767 |
| trial43 | 0.78754±0.00012 | 0.27800±0.00014 | +0.00097 | +0.00136 | 1932 |

Seed-lər 42,1,2,3 (eyni split/fold). Cütlənmiş fərqlər 12/12 müsbət, seed std-dən (~0.0003) böyük → real kiçik qazanc, lakin ΔAUC <+0.001 və ΔPR <+0.003: qəbul meyarına SINIRDA çatmır. Tövsiyə: tətbiq etmə; trial48 parametrlərini B2 axtarışının başlanğıcı (enqueue) et. Ümumi pattern: lr≈0.02, depth 5, gamma≈2.7, min_child_weight 60-100, colsample≈0.7, subsample≈0.75-0.8, ~1800 ağac. Təklif: `configs/training_tuned_proposal.yaml` (training.yaml dəyişməyib). Qeyd: uzun ağac sayı = təxminən 2x inference/train vaxtı.

## A5 imbalance (baseline params, sabit n_est)
| variant | AUC | PR | fold std | Brier | ECE |
|---|---|---|---|---|---|
| none | 0.7869 | 0.2768 | 0.0010 | 0.0661 | 0.0023 |
| spw=sqrt(neg/pos) | 0.7859 | 0.2753 | 0.0016 | 0.0832 | 0.1064 |
| spw=neg/pos (11.4) | 0.7846 | 0.2751 | 0.0006 | 0.1624 | 0.2726 |
Nəticə: weighting həm sıralamanı, həm kalibrasiyanı pisləşdirir → rədd. SMOTE icra edilmədi (lazım olmadı).

## A6 monotonic
İşarə yoxlaması (train, Spearman): ext_source_1/2/3 -0.15/-0.15/-0.17, ft_ext_source_mean -0.20, min -0.18, prod -0.16; decillər monoton azalan, YALNIZ ft_ext_source_prod istisna (10-cu decil 0.0452 > 9-cu 0.0383). ft_ext_source_missing_cnt qeyri-monoton say kimi məhdudlaşdırılmadı. Başqa feature məhdudlaşdırılmadı.
| variant | AUC | PR | Brier | ECE |
|---|---|---|---|---|
| control | 0.7869 | 0.2768 | 0.0661 | 0.0023 |
| mono ext_source_1..3 | 0.7871 | 0.2763 | 0.0661 | 0.0021 |
| mono + ft_ext_source_mean/min/prod | 0.7861 | 0.2754 | 0.0662 | 0.0036 |
Nəticə: təsir meyardan kiçik/mənfi (tək seed 42 ölçüsü, seed variansı ~0.0003) → rədd; ext_source_1..3 məhdudiyyəti yalnız izahlıq üçün zərərsiz opsiyadır.

## Testlər
`python -m pytest -q` (worktree): 148 passed (141 köhnə + 7 yeni, `tests/unit/test_models_tune.py`; GPU testi GPU yoxdursa skip). 
Kodlar: src/models/tune_optuna.py, src/models/experiments.py (A5/A6). Xam nəticələr: artifacts/optuna/experiments_{imbalance,monotone}.json.
