# 04 → 01: Phase B2 (XGBoost Optuna, donmuş feature set)
Feature set: B1 + w_/trend_/prevst_/bureauac_ (354 feature, DB mənbəyi, yalnız role='train', 5-fold, seed 42 split; holdout/test yox). Hamısı cuda (booster device assert), gpu.lock ilə.

## Study xgb-b2-frozen-v2
artifacts/optuna/xgb-b2-frozen-v2.db (+ _summary.json). TPE seed 42, MedianPruner, n_jobs 1, max_depth 4-8, lr 0.01-0.05, ES (100 raund, max 4000) yalnız fold-train daxili 10%-də. Birinci trial = A4 trial48 (enqueue; ES AUC 0.7892).
4 saatlıq timeout 96 trialda dayandırdı (100 hədəf): 70 complete, 26 pruned, 0 fail, OOM yox. Trial ~150-210 s. ES-OOF top: #41 0.7902/0.2827, #80 0.7901/0.2827, #85 0.7901/0.2831 (plato).

## Re-measure (sabit n_estimators = ort. best_iter x1.1, ES yox; seeds 42/1/2/3; control = eyni 354 feature + training.yaml params)
| config | n_est | AUC mean±std | PR mean±std | ΔAUC | ΔPR | qərar |
|---|---|---|---|---|---|---|
| control | 900 | 0.78944±0.00014 | 0.28055±0.00070 | - | - | ref |
| trial41 | 3178 | 0.79110±0.00021 | 0.28404±0.00026 | +0.00166 | +0.00350 | QƏBUL |
| trial80 | 3454 | 0.79079±0.00009 | 0.28390±0.00037 | +0.00135 | +0.00336 | QƏBUL |
| trial85 | 3172 | 0.79099±0.00010 | 0.28397±0.00050 | +0.00154 | +0.00343 | QƏBUL |

Hər üçü qəbul meyarını (ΔAUC ≥ +0.001 və ΔPR ≥ +0.003) ödəyir; seed std ≤0.0002 AUC. Ən yaxşı: trial41 → configs/training_frozen_v2_proposal.yaml.
Params trial41: {"max_depth": 6, "learning_rate": 0.0103, "min_child_weight": 9.5493, "colsample_bytree": 0.3107, "subsample": 0.8529, "gamma": 1.2928, "reg_lambda": 10.7627, "reg_alpha": 5.0163, "max_bin": 256, "n_estimators": 3178}
Pattern: lr ≈0.01-0.017, colsample ≈0.23-0.33 (aşağı), reg_alpha 5-7, min_child_weight 3-14, ~3000+ ağac. Xərc: ağac sayı ~3.5x baseline (latency/size 06 üçün qeyd).
Kümülyativ: köhnə baseline 0.7869/0.2768 → B1 0.7867 → frozen 354 control 0.7894/0.2806 → trial41 0.7911/0.2840 (hamısı train OOF; holdout açılmayıb).
GPU: temp max ~65 C, throttling/OOM yox.

## A7 (davam edir) — aşağıda yenilənəcək

## A7 (stopped by decision)
- LightGBM lgbm-a7-frozen-v2 (CPU, n_jobs 6): 22 trialda dayandırıldı (18 complete / 4 pruned), plato; ən yaxşı trial21 ES AUC 0.78975 / PR 0.28223. Re-measure not run (C1-də 5 seed ölçüldü: 0.79076±0.00007 / 0.28352).
- CatBoost catboost-a7-frozen-v2 (GPU, gpu_ram_part 0.6, border_count 128, GPU mem ~6.1 GB): 30→15-ə endirildi, sonra 4 complete trialda dayandırıldı; ən yaxşı ES 0.78585. Re-measure not run. Qeyd: mənim zəncirvari əmrim LightGBM öldürüləndən sonra CatBoost-u avtomatik başlatdı; bunu dayandırdım, sonra koordinatorun qərarı ilə dayandırıldı. Hər dayandırmada gpu.lock silindi.
- Ayrıca XGB B2 re-measure ləğv olundu: eyni ölçmə B2 job-unun içində edilmişdi (yuxarıdakı cədvəl).

## C1/C2 → 04-to-05-candidate.md
