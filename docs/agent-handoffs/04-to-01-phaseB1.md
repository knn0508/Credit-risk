# 04 → 01: Phase B1 (runner, B1 reference, feature-set ablations)
Branch agent/04-modeling (improvements merged first). Protokol: seed 42 split/fold-lar DB-dən, `assert_protocol` ilə mövcud make_split/cv_folds-a bərabərlik yoxlanıb (246 008 train sətri; holdout/test yüklənmir). Params = configs/training.yaml model_params.xgb (+subsample 0.8 default), sabit n_estimators 900, early stopping yox. Hamısı cuda (booster device assert), GPU lock hər job-da alınıb/silinib. Raw nəticə: artifacts/ablation_b1/b1-20261201.json.

## 1. Runner dəyişiklikləri
- `src/models/data_source.py`: `load_train(cfg, source, include_prefixes, exclude_prefixes, feature_groups, drop)`; `--source db|parquet` (default parquet, köhnə yol işləyir), `--feature-groups`, `--include-prefixes`, `--exclude-prefixes`, `--drop`. v2 sütunları (w_, trend_, prevst_, bureauac_) defolt OFF; `excluded_drift_prefixes` (0003/0007) həmişə tətbiq olunur (include edilmiş v2 sütunlarına da). Sütun sırası: v1, ft_, seçilmiş v2, namizəd qruplar (v1 sırası köhnə yolla eynidir; B1 = 240 feature, köhnə 242 − 2 annuity).
- benchmark.py və tune_optuna.py eyni flag-ları alır. `src/models/ablate.py`: B1 + variantlar, GPU lock, leakage stop (>+0.02), re-measure mərhələsi.
- Qeyd (kontrakt): `bundle.save_bundle` hələ `feature_groups`/v2 sütun siyahısını metadata-ya yazmır; qəbul olunan v2 sütunları/namizəd qruplar üçün serving və bundle kontraktı Agent 01 qərarıdır (feature_names artıq tam siyahını saxlayır; v2 sütunları DB/processed_v2 mənbəsindən gəlməlidir).

## 2. B1 reference (240 feature, 3 seed)
AUC 0.7867 (seed 42: 0.7867, 1: 0.7864, 2: 0.7868), PR 0.2767, fold std ~0.0013, ECE 0.002. Köhnə baseline 0.7869/0.2768 → annuity çıxarmağın dəyəri ΔAUC −0.0002, ΔPR −0.0001 (seed səviyyəsində, əhəmiyyətsiz). ~60 s/CV.

## 3. v2 qrupları (B1-ə qarşı; 3 seed ortalama, re-measure keçənlər)
| variant | feat | AUC | PR | ΔAUC | ΔPR | qərar |
|---|---|---|---|---|---|---|
| add_w_ | 297 | 0.7886 | 0.2792 | +0.0019 | +0.0025 | QƏBUL |
| add_trend_ | 249 | 0.7877 | 0.2782 | +0.0010 (0.00098) | +0.0016 | rədd (həddin altında) |
| add_prevst_ (seed 42) | 265 | 0.7867 | 0.2762 | −0.0001 | −0.0007 | rədd |
| add_bureauac_ (seed 42) | 263 | 0.7873 | 0.2766 | +0.0005 | −0.0003 | rədd |
| add_w_trend (əlavə) | 306 | 0.7885 | 0.2794 | +0.0018 | +0.0027 | QƏBUL |
| add_v2_all | 354 | 0.7895 | 0.2807 | +0.0028 | +0.0041 | QƏBUL (ən yaxşı) |
`add_w_trend` plan xaricində əlavə olunub (pozitiv qrupların birləşməsi). prevst_/bureauac_ tək-tək fayda vermir, lakin hamısı birlikdə w_+trend_-dən +0.001 AUC/+0.0013 PR yaxşıdır (qarşılıqlı təsir, sübut deyil; seed variansı ~0.0003). bureauac_ 23 sütun (annuity 2 xaric). Naməlum: bu əlavə qazanc drift-flaqlı sütunlardan (prevst coverage fərqi, PSI ≤0.061) gəlirsə qeyri-sabit ola bilər.
Ən böyük tək sıçrayış +0.0028 (≪ +0.02): leakage siqnalı yoxdur.

## 4. Namizəd qruplar (03) və removal qrupları (seed 42; heç biri re-measure həddinə çatmadı)
Namizəd (ΔAUC/ΔPR): ext_weighted +0.0001/+0.0007; ext_x_age +0.0001/+0.0006; ext_x_tenure +0.0002/+0.0006; ext_x_annuity 0.0000/−0.0007; extra_ratios 0.0000/−0.0005; add_all −0.0003/−0.0007 → hamısı rədd.
Removal (ΔAUC/ΔPR, feat): docs_keep_3 −0.0003/−0.0001 (221); housing_mode_medi +0.0004/+0.0002 (212); housing_medi +0.0004/−0.0009 (226); raw_days_dups −0.0002/−0.0010 (236); ext_min_prod 0.0000/−0.0001 (238); zero_gain −0.0002/0.0000 (211); bottom10 −0.0003/−0.0014 (216); bottom25 −0.0002/−0.0005 (180); bottom40 +0.0005/+0.0001 (143); corr099_lowgain +0.0001/+0.0001 (207); corr095_lowgain 0.0000/−0.0002 (180) → hamısı rədd (qəbul meyarı yox). Qeyd: bottom40pct (143 feat) və corr095/bottom25 (180) B1 ilə praktik eynidir → parsimony üçün namizəd, lakin AUC qazancı iddiası yoxdur (single seed).

## 5. Donmuş feature set təklifi (B2-yə giriş)
- Baza: B1 (240 feature = 242 − bureau_amt_annuity_sum/_mean), annuity prefiksləri 0007 ilə xaric.
- Qəbul olunan v2 qrupları: `--include-prefixes w_ trend_ prevst_ bureauac_` (354 feature; ΔAUC +0.0028, ΔPR +0.0041). Mühafizəkar alternativ: `w_ trend_` (306 feature; +0.0018/+0.0027) — yeni drift riski daşımır.
- Namizəd qruplar: heç biri. Removal: heç biri.
- Tövsiyə: Agent 01 qərar verir; metriklərə görə 354, drift-ehtiyata görə 306. İki variantı B2-də eyni study-də `--include-prefixes` ilə ölçmək olar. Optuna B2 başlanmayıb.

## 6. GPU
RTX 4060 Laptop; temp max ~65 C, util orta ~40-50%, throttling və OOM yox. Lock yalnız mənim job-larımda alındı (digər agent lock-u ilə toqquşma olmadı).
