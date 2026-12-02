# Model card — xgb-frozenv2-20261202-c0b4bb4
Status: **validated** (texniki; approve edilməyib; risk_policy approved_provisional, biznes təsdiqi YOXDUR; yalnız DEMO/PROTOTİP) · Hesabat tarixi: 2026-12-02 ·
Seed 42 · data_version: v2-4ca78ce5f83cb · git c0b4bb4 · Train cihazı: cuda (NVIDIA GeForce RTX 4060 Laptop GPU), inference CPU (max|cpu−gpu| 1.5e-6;
GPU bit-dəqiq deyil). xgboost 3.4.1, python 3.13.9.

## Məqsəd və istifadə
Home Credit müraciətləri üçün defolt ehtimalı və Low/Medium/High risk bandı. **Qərar dəstəyidir; avtomatik təsdiq/rədd yoxdur.**
Yalnız demo/akademik prototip (decisions/0004). Nəzərdə tutulmayan: avtomatik qərar, real kredit qərarı, Home Credit-dən kənar populyasiya, həssas
atributla birbaşa qərar. Tənzimləmə qeydləri (Aİ AI Act yüksək risk, GDPR) baseline model card-ı ilə eynidir: reports/model_card_xgb-20261124-a9b6c81.md.

## Data və protokol
application_train 307 511 (defolt 8.073%); train 246 008 / holdout 61 503 (seed 42, stratified); train-də 5-fold OOF. Kalibrasiya və hədlər yalnız OOF-da,
holdout-dan əvvəl dondurulub (reports/frozen_d2_xgb-frozenv2-20261202-c0b4bb4.json). **Holdout əvvəllər baseline üçün açılıb; bu namizəd üçün bir dəfə açılıb**
(decisions/0005). application_test istifadə olunmur. Feature-lar 354: v1 + 23 ft_ + v2 (w_ 57, trend_ 9, prevst_ 25, bureauac_ 23; data/credit.duckdb
processed_v2). Xaric: code_gender (0002), bureau_balance törəmələri (0003), bureau annuity (0007). Model: tək XGBoost (Optuna trial41, 3178 ağac).

## Performans
| | ROC-AUC | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| Holdout | **0.7946** (CI 0.7882–0.8012) | **0.2995** (baza 0.081) | **0.06504** | **0.0022** |
| OOF (train CV) | 0.7911 (CI 0.7879–0.7945) | 0.2843 | 0.06569 | 0.0029 |
| Baseline e5bb45f holdout | 0.7900 (0.7832–0.7969) | 0.2904 | 0.06549 | 0.0021 |
High=müsbət (holdout): precision 0.317, recall 0.392.

## Kalibrasiya və risk bandı
Platt (OOF-da fit, Brier üzrə seçim). Hədlər: low_max **0.026554**, medium_max **0.194462** (**fərziyyə, biznes təsdiqi yoxdur**).
| Band | Pay (holdout) | Defolt dərəcəsi | Lift |
|---|---|---|---|
| Low | 30.0% | 1.50% | 0.19 |
| Medium | 60.0% | 7.43% | 0.92 |
| High | 10.0% | 31.7% | 3.93 |
Köhnə hədlər (0.0274/0.1915) eyni modeldə: Low 31.1% / Medium 58.7% / High 10.2% (31.5%). Band payları biznes tutumu ilə uzlaşdırılmalıdır.

## İzahlılıq
SHAP TreeExplainer (shap_tree), `explanation_space: log_odds`, xam model. Qlobal top-10 (holdout): ft_ext_source_mean, ext_source_1, ft_credit_term,
ft_credit_goods_ratio, amt_annuity, ext_source_3, ext_source_2, name_education_type, ft_ext_source_min, ft_ext_source_prod; ən güclü v2 bureauac_active_util (#11).
v2 qruplarının payı 19.5%. ext_source_* / ft_ext_source_* korrelyasiyalıdır. SHAP model davranışıdır, səbəb-nəticə sübutu deyil. Leakage baxışı: şübhəli dominant feature yoxdur.

## Fairness audit (statistik)
reports/subgroups_xgb-frozenv2-20261202-c0b4bb4_{oof,holdout}.md. Kalibrasiya böyük qruplarda |gap| ≤ 0.017. **Məlum fərqlər:** yaş (<30 High 17.8% vs 60+ 2.8%;
baseline 17.2 / 3.1 → yayılma 14.1 → 15.0 pp **genişlənib**, defolt fərqini izləyir), gender-proksi (M 12.7% vs F 8.6%, code_gender modeldə yoxdur), region
(rating 3 17.2% vs 1 3.7%). Digər qruplarda dəyişiklik kiçikdir. v2 feature-ları zəif proksidir (gender AUC 0.64, yaş R² 0.18). Ədalətlilik sübutu iddia edilmir;
yaş fərqləri biznes/hüquqi baxış tələb edir.

## Məhdudiyyətlər
- Zaman sütunu yoxdur; təsadüfi split gələcək sürüşməni ölçmür. Adversarial AUC 0.92 (qalıq train/test sürüşməsi); holdout bunu əks etdirmir.
- prevst_: "əvvəlki müraciət yoxdur" train 5.35% vs test 1.94%; cnt=0 kimi kodlanır — serving eyni koddan (src/data/aggregate_v2.py) 0 verməlidir, NaN yox.
- Hədlər və FN:FP xərc nisbəti fərziyyədir. OOF ~96 trial Optuna + ensemble seçimi səbəbindən mülayim optimistikdir; holdout təkrar istifadəsi (0005).
- GPU train bit-dəqiq deyil (~1e-6). 3178 ağac: baseline-dan ~3.5× çox inference xərci (latency).
