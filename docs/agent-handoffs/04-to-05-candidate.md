# 04 → 05: namizəd model (Phase C2) — UNVALIDATED
Bundle: `artifacts/models/xgb-frozenv2-20261202-c0b4bb4/` (model.joblib = OrdinalEncoder+XGBClassifier Pipeline, preprocessor.joblib=None, feature_names.json, metadata.json, split.json, oof_predictions.parquet, background.parquet). calibrator yoxdur, validation_status=unvalidated. Holdout AÇILMAYIB (decisions/0005: final namizəd üçün 05 bir dəfə açır; baseline üçün əvvəl açıldığı qeyd edilməlidir).

## Model
- Tək XGBoost (C1-də ensemble qəbul meyarını keçmədi, sadəlik → tək model). Params (Optuna xgb-b2-frozen-v2 trial41): max_depth 6, lr 0.010296, n_estimators 3178 (ort. ES best_iter x1.1), min_child_weight 9.55, colsample_bytree 0.311, subsample 0.853, gamma 1.293, reg_lambda 10.76, reg_alpha 5.016, max_bin 256, tree_method hist.
- Train: GPU (cuda, NVIDIA GeForce RTX 4060 Laptop), booster sonra device=cpu; CPU-da yüklə+proqnoz yoxlanıb (2000 sətir, max|cpu−gpu| 1.5e-6). xgboost 3.4.1, python 3.13.9 (tam versiyalar metadata.json-da).
- Seeds: split/CV seed 42; model seed 42 (bundle fit bütün 246 008 train sətirində). OOF ölçmələri 5 model seed-i (42,1,2,3,4).

## Feature-lar (354)
- Mənbə: `data/credit.duckdb` (processed_v2, data_version **v2-4ca78ce5f83cb**), yalnız role='train'.
- v1 sütunları + 23 ft_ (src.features ApplicationFeatures/AggregateFeatures) + v2 qrupları `w_` (57), `trend_` (9), `prevst_` (25), `bureauac_` (23). Namizəd qrup / removal yoxdur.
- Xaric: code_gender (0002, protected); drift (0003 + 0007): bureau_months_*, bureau_dpd_*, bureau_has_bb_sum, bureau_amt_annuity_*, bureauac_active/closed_annuity_* — tam siyahı metadata.excluded_drift_features.
- Serving: v2 sütunları processed_v2-dəki xam aqreqatlardır (src/data/aggregate_v2.py, SK_ID_CURR səviyyəsində); 06 bunları sorğu anında eyni koddan (və ya DB-dən) verməlidir, əks halda NaN olur (model NaN-ı qəbul edir, lakin paylanma fərqli olar). ft_ sütunları add_ft ilə.

## OOF (train, 5-fold, seed 42 split)
- Bundle-dakı oof_predictions.parquet: seed 42 modelinin OOF-u (sk_id_curr, fold, p_raw, target): AUC 0.79112, PR 0.28429.
- 5 seed ortalaması: AUC 0.79108 ± 0.00019, PR 0.28403 ± 0.00023. Eyni feature set + köhnə params (control): 0.78938 / 0.28048. Köhnə approved baseline (242 feat): 0.7869 / 0.2768.
- Blend-lər (raw prob; nested over folds) tək modeldən yaxşı deyil: weighted 0.79139/0.28469 (ΔAUC +0.0003), stack 0.79138/0.28482, average 0.79070/0.28483.
- Per-seed component OOF-ları: artifacts/ensemble_c1/c1-20261202/*.parquet; results.json.

## 05 üçün açıq işlər
Kalibrasiya, risk band hədləri (OOF-da), fairness/proxy auditi (v2 və ft_ yaş/ailə proksiləri), holdout-un bir dəfəlik açılması, drift (prevst_ coverage fərqi train 5.35% vs test 1.94%; adversarial AUC 0.92 qalıq sürüşmə). Latency: 3178 ağac (köhnə 900) — 06 üçün qeyd.
