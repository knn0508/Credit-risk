# 0006 — Ensemble bundle kontraktı (genişləndirmə, geriyə uyğun)
Status: qəbul (Agent 01), 2026-12-01. docs/contracts/model-bundle.md-ə əlavədir.

metadata.json-a ixtiyari açar `ensemble` əlavə olunur. Açar YOXDURSA bundle köhnə tək-model bundle-dır (davranış dəyişmir).
```json
"ensemble": {
  "type": "average | weighted | stack",
  "components": [{"name": "xgb", "algorithm": "xgb", "path": "components/xgb/model.joblib",
                   "feature_names_path": "components/xgb/feature_names.json",
                   "weight": 0.5, "train_device": "cuda"}],
  "meta_model": "meta.joblib | null",
  "output": "p_raw"
}
```
- Hər komponent eyni `preprocessor.joblib` çıxışını (və ya öz `feature_names_path` alt çoxluğunu) alır; `predict_proba[:,1]` verir.
- average: orta; weighted: Σ weight_i·p_i (weights cəmi 1); stack: meta_model.predict_proba(stack([p_i])) (LogReg, nested OOF-da fit).
- Nəticə `p_raw` olur, sonra mövcud `calibrator.joblib` → `p_cal` → band. Kalibrator/risk_policy axını dəyişmir.
- Komponentlər CPU-da yüklənib proqnoz verməlidir (train_device GPU ola bilər; inference CPU-only).
- `/model-info` komponent siyahısını (name, algorithm, weight) və ensemble.type-ı qaytarır; SHAP üçün: ensemble-də izah
  `shap_component` metadata açarında göstərilən komponentə (default: ən çox çəkili tree komponent) görə verilir və cavabda qeyd olunur.
- Köhnə bundle-lar (ensemble yoxdur) dəyişməz işləməlidir (test məcburi).
