# 05 → 01: Phase D1/D3/D4 (holdout-suz hissə) — xgb-frozenv2-20261202-c0b4bb4
Holdout AÇILMAYIB (decisions/0005). Bütün rəqəmlər train-OOF / train sətirləri. application_test istifadə olunmayıb.

## D1 — Kalibrasiya + hədlər
- `python -m src.evaluation.run_oof artifacts/models/xgb-frozenv2-20261202-c0b4bb4 0.027420832207915028 0.191470512824765`
  → bundle-a `calibrator.joblib` (Platt), `reports/oof_xgb-frozenv2-20261202-c0b4bb4.json` (köhnə format + `proposal_monotone`, `previous_thresholds_applied`).
- CV over OOF (5-fold, seed 42): raw Brier 0.065687 / ECE 0.00295; **Platt 0.065686 / 0.00290 (seçildi, min Brier)**; isotonic 0.065712 / 0.00037.
  OOF ECE ≤0.005 ✓. Holdout ECE ≤0.005 yalnız D2-də.
- Hədlər (fərziyyə, proposal; eyni meyar: band ≥10%, max High/Low defolt nisbəti):

| variant | low_max | medium_max | Low pay/defolt | Medium pay/defolt | High pay/defolt (lift) | monoton |
|---|---|---|---|---|---|---|
| **YENİ təklif** | 0.026554 | 0.194462 | 30.0% / 1.47% | 60.0% / 7.64% | 10.0% / 30.5% (3.77) | bəli |
| köhnə hədlər, yeni p_cal | 0.027421 | 0.191471 | 31.1% / 1.50% | 58.6% / 7.68% | 10.3% / 30.2% (3.73) | bəli |
| baseline e5bb45f öz OOF-u | 0.027421 | 0.191471 | 30.0% / 1.50% | 60.0% / 7.72% | 10.0% / 29.9% (3.70) | bəli |

  Qərar 01-indir: yeni hədlər (eyni 30/60/10 paylar) və ya köhnə hədləri saxlamaq (paylar ~1 pp sürüşür). configs/risk_policy.yaml 01-in sahibliyindədir — dəyişdirilməyib.

## D3 — SHAP / leakage (train 5000 nümunə, seed 42, CPU)
- TreeSHAP (xgboost pred_contribs, CPU), additivlik xətası 2e-5; ShapExplainer (shap.TreeExplainer) ilə 20 sətirdə fərq 0.0.
- Top-10: ft_ext_source_mean 0.278, ext_source_1, ft_credit_term, ft_credit_goods_ratio, amt_annuity, ext_source_3, name_education_type, ext_source_2,
  ft_ext_source_min, ft_ext_source_prod; ən güclü v2 bureauac_active_util #11 (0.062). Top-30: reports/shap_proxy_xgb-frozenv2-20261202-c0b4bb4.json.
- Qrup payı: v1 56.2%, ft_ 24.4%, bureauac_ 6.7%, w_ 6.6%, prevst_ 5.2%, trend_ 0.9%.
- Leakage: dominant feature yoxdur (top-1 6.8%); v2 aqreqatları kodda DAYS_*/MONTHS_BALANCE ≤ 0 filtrlidir (aggregate_v2.py). Evristik qalıq risk: bureau CREDIT_ACTIVE snapshot tarixi.
- Risklər: prevst_ "əvvəlki müraciət yoxdur" train 5.35% vs test 1.94% (train-də cnt=0 kimi kodlanır, NaN deyil → **06: serving 0 verməlidir**);
  adversarial AUC 0.92 qalıq sürüşmə; bureau_days_credit_enddate_max (SHAP #24) adversarial top-5 drift sütunu; 3178 ağac latency.

## D4 — Fairness (OOF; baseline e5bb45f ilə, hər biri öz hədləri ilə)
reports/subgroups_xgb-frozenv2-20261202-c0b4bb4_oof.md (run_audit cədvəlləri + müqayisə + proxy).
| atribut | High-pay yayılması new / old | AUC yayılması new / old | max |calib gap| new |
|---|---|---|---|
| yaş | 15.4 / 15.1 pp (genişlənib) | 4.7 / 4.7 pp | 0.0012 |
| code_gender (audit) | 4.3 / 4.5 pp | 1.0 / 0.8 pp | 0.0085 (M −0.0085) |
| region_rating_client | 12.9 / 13.0 pp | 0.7 / 0.5 pp | 0.0011 |
| name_education_type | 9.8 / 9.3 pp (genişlənib) | 2.6 / 2.7 pp | 0.0079 |
| occupation_type | 24.1 / 24.0 pp | 9.1 / 7.8 pp (genişlənib; Secretaries n=1047 AUC 0.712) | 0.026 (Low-skill Laborers) |
| name_family_status | 8.6 / 9.0 pp | 3.5 / 4.0 pp | 0.0028 |
(n≥1000 qruplar.) Açıq deyilir: yaş və təhsil üzrə band fərqi azca, peşə üzrə AUC fərqi daha çox genişlənib; dəyişikliklər kiçikdir və defolt dərəcələrini izləyir.
Proxy: v2-only HistGB gender AUC 0.64, yaş R² 0.18 (v1 blok 0.90 / ~1.0); ən güclü v2 |Spearman|: yaş 0.20 (bureauac_closed_days_since_first), gender 0.12 (bureauac_active_credit_sum) → v2 zəif proksidir.

## D2-də nə işlənəcək (01/istifadəçi təsdiqindən sonra, BİR dəfə)
Dondurulmuş: model, calibrator.joblib, seçilən hədlər. `run_holdout` (holdout ROC/PR-AUC + CI, Brier, ECE ≤0.005 yoxlaması, reliability, band payları/defolt,
confusion, cost), `run_audit ... holdout`, holdout SHAP (5000), hesabat/model card PENDING bölmələrinin doldurulması, "holdout əvvəl baseline üçün açılıb" qeydi.
Holdout nəticəsinə görə hədd/model dəyişməyəcək.

## Kod
src/evaluation/run_oof.py (opsional köhnə hədd müqayisəsi), thresholds.is_monotone, src/evaluation/proxy_audit.py, src/evaluation/run_phase_d_oof.py
(yalnız db.load_split('train')). Testlər: tests/evaluation/test_proxy_audit.py.
