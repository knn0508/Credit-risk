# Model card — xgb-frozenv2-20261202-c0b4bb4 — QARALAMA
Status: **unvalidated** (holdout D2 gözləyir; approve edilməyib) · Hesabat tarixi: 2026-12-02 · Seed 42 · data_version: v2-4ca78ce5f83cb · git c0b4bb4
Train cihazı: cuda (NVIDIA GeForce RTX 4060 Laptop GPU), inference: CPU (yoxlanılıb, max|cpu−gpu| 1.5e-6). xgboost 3.4.1, python 3.13.9.

## Məqsəd və istifadə
Home Credit müraciətləri üçün defolt ehtimalı və Low/Medium/High risk bandı. **Qərar dəstəyidir; avtomatik təsdiq/rədd yoxdur.**
Yalnız demo/akademik prototip (decisions/0004). Nəzərdə tutulmayan: avtomatik qərar, real kredit qərarı, Home Credit-dən kənar populyasiya,
həssas atributla birbaşa qərar. Tənzimləmə qeydləri baseline model card-ı ilə eynidir (reports/model_card_xgb-20261124-a9b6c81.md, Aİ AI Act yüksək risk).

## Data və protokol
application_train 307 511 (defolt 8.073%); train 246 008 / holdout 61 503 (seed 42, stratified); train-də 5-fold OOF. Kalibrasiya və hədlər yalnız OOF-da.
Holdout əvvəllər baseline üçün bir dəfə açılıb (decisions/0005); bu namizəd üçün **PENDING D2 (holdout not opened)**. application_test istifadə olunmur.
Feature-lar 354: v1 + 23 ft_ + v2 (w_ 57, trend_ 9, prevst_ 25, bureauac_ 23; data/credit.duckdb processed_v2). Xaric: code_gender (0002),
bureau_balance törəmələri (0003), bureau annuity (0007). Model: tək XGBoost (Optuna trial41, 3178 ağac; ensemble C1-də üstün olmadı).

## Performans
| | ROC-AUC | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| OOF (train CV) | 0.7911 (CI 0.7879–0.7945) | 0.2843 (baza 0.081) | 0.06569 (Platt CV) | 0.0029 |
| Holdout | PENDING D2 (holdout not opened) | PENDING D2 | PENDING D2 | PENDING D2 (hədəf ≤0.005) |
Baseline e5bb45f: OOF 0.7869/0.2768; holdout 0.790/0.290, Brier 0.0655, ECE 0.0021.

## Kalibrasiya və risk bandı
Platt (OOF-da fit, Brier üzrə seçim; isotonic ECE-də yaxşı, Brier-də pis). Təklif olunan hədlər (**fərziyyə, biznes təsdiqi yoxdur**):
low_max 0.02655, medium_max 0.19446.
| Band | Pay (OOF) | Defolt (OOF) | Lift | Holdout |
|---|---|---|---|---|
| Low | 30.0% | 1.47% | 0.18 | PENDING D2 |
| Medium | 60.0% | 7.64% | 0.95 | PENDING D2 |
| High | 10.0% | 30.5% | 3.77 | PENDING D2 |

## İzahlılıq
SHAP TreeExplainer (shap_tree), `explanation_space: log_odds`, xam model. Qlobal (train 5000 nümunə) top-10: ft_ext_source_mean, ext_source_1, ft_credit_term,
ft_credit_goods_ratio, amt_annuity, ext_source_3, name_education_type, ext_source_2, ft_ext_source_min, ft_ext_source_prod; ən güclü v2: bureauac_active_util (#11).
v2 qruplarının payı 19.5% (bureauac_ 6.7, w_ 6.6, prevst_ 5.2, trend_ 0.9). Holdout SHAP: PENDING D2. ext_source_* / ft_ext_source_* korrelyasiyalıdır.
SHAP model davranışıdır, səbəb-nəticə sübutu deyil. Leakage baxışı: şübhəli dominant feature yoxdur.

## Fairness audit (statistik, OOF)
reports/subgroups_xgb-frozenv2-20261202-c0b4bb4_oof.md. Fərqlər baseline ilə praktik olaraq eynidir: yaş <30 High 18.1% vs 60+ 2.7% (baseline 17.9/2.8),
gender-proksi M 12.9% vs F 8.5% (code_gender modeldə yoxdur), region rating 3 16.6% vs 1 3.7%. Yaş və təhsil üzrə High-pay yayılması azca genişlənib
(+0.3 / +0.6 pp), peşə üzrə AUC yayılması 7.8 → 9.1 pp. v2 feature-ları zəif proksidir (gender AUC 0.64, yaş R² 0.18). Holdout audit: PENDING D2. Ədalətlilik sübutu iddia edilmir.

## Məhdudiyyətlər
- Zaman sütunu yoxdur; təsadüfi split gələcək sürüşməni ölçmür. Adversarial AUC 0.92 (qalıq train/test sürüşməsi), prevst_ "əvvəlki müraciət yoxdur" payı train 5.35% vs test 1.94%.
- Serving v2 sütunlarını eyni koddan (src/data/aggregate_v2.py) verməlidir; "əvvəlki müraciət yoxdur" = cnt 0 (NaN deyil).
- Hədlər və FN:FP xərc nisbəti fərziyyədir. Seçim OOF-da çox cəhdlə (Optuna) edilib → OOF mülayim optimistikdir; holdout təkrar istifadəsi (0005).
- 3178 ağac: baseline-dan ~3.5× çox inference xərci.
