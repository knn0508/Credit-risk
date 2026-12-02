# Validation report — xgb-frozenv2-20261202-c0b4bb4 — QARALAMA (Phase D1, holdout-suz)
Protokol: reports/evaluation-protocol.md, decisions/0001, 0005, 0007. Bütün rəqəmlər train-OOF (246 008 sətir, 5-fold, seed 42) və ya
train sətirləridir. **Holdout AÇILMAYIB** (decisions/0005: final namizəd üçün bir dəfə, Agent 01/istifadəçi təsdiqindən sonra = D2).
Qeyd (0005, məcburi): eyni holdout əvvəllər baseline `xgb-20261124-a9b6c81` / `xgb-20261125-e5bb45f` üçün açılıb. application_test istifadə olunmayıb.
Status: **unvalidated** (D2 tamamlanana qədər). Train: GPU (cuda, NVIDIA GeForce RTX 4060 Laptop), inference CPU (max|cpu−gpu| 1.5e-6, 2000 sətir).

1. **Xülasə (OOF):** ROC-AUC 0.7911 (bootstrap 95% CI 0.7879–0.7945), PR-AUC 0.2843 (baza 0.0807). 5 seed: 0.79108 ± 0.00019.
   Baseline e5bb45f OOF 0.7869/0.2768 → ΔAUC +0.0042, ΔPR +0.0075. Holdout: **PENDING D2 (holdout not opened)**.
2. **Model:** tək tuned XGBoost (Optuna trial41, 3178 ağac, depth 6), 354 feature = v1 + 23 ft_ + 114 v2 (w_ 57, trend_ 9, prevst_ 25,
   bureauac_ 23). Xaric: code_gender (0002), bureau_balance törəmələri (0003) və bureau annuity (0007). Seçim B2/C1-də OOF-da edilib
   (Optuna + ensemble müqayisəsi) → OOF mülayim optimistikdir; qərarlı rəqəm holdout olacaq.
3. **Kalibrasiya (OOF, 5-fold CV over OOF, seed 42):**
   | metod | Brier | ECE (10 quantile bin) |
   |---|---|---|
   | raw | 0.065687 | 0.00295 |
   | **Platt (seçildi, min Brier)** | **0.065686** | **0.00290** |
   | isotonic | 0.065712 | 0.00037 |
   Protokola görə Brier üzrə seçim → Platt (baseline ilə eyni metod). Fərqlər çox kiçikdir; raw model artıq yaxşı kalibrlidir. Isotonic ECE-də
   daha yaxşıdır, lakin Brier-də pisdir və pilləli çıxış verir. `calibrator.joblib` bundle-a yazıldı (PlattCalibrator, bütün OOF-da fit).
   Reliability (kalibrlənmiş, in-sample): aşağı 2 desildə kiçik artıq qiymətləndirmə (0.0091 vs 0.0081; 0.0162 vs 0.0133), yuxarı desildə
   0.311 vs 0.305. **OOF ECE 0.0029 ≤ 0.005** hədəfi ödənir; holdout ECE ≤ 0.005 yalnız D2-də yoxlanıla bilər.
4. **Hədd təklifi (OOF, fərziyyə; biznes təsdiqi yoxdur):** eyni meyar (hər band ≥10%, max High/Low defolt nisbəti, grid Low 30–60% / High 10–25%).
   | variant | low_max | medium_max | Low pay / defolt | Medium pay / defolt | High pay / defolt (lift) | High prec / recall | monoton |
   |---|---|---|---|---|---|---|---|
   | **YENİ (təklif)** | **0.02655** | **0.19446** | 30.0% / 1.47% | 60.0% / 7.64% | 10.0% / 30.5% (3.77) | 0.305 / 0.377 | bəli |
   | KÖHNƏ hədlər yeni p_cal-da | 0.02742 | 0.19147 | 31.1% / 1.50% | 58.6% / 7.68% | 10.3% / 30.2% (3.73) | 0.302 / 0.384 | bəli |
   | baseline e5bb45f (öz OOF-u) | 0.02742 | 0.19147 | 30.0% / 1.50% | 60.0% / 7.72% | 10.0% / 29.9% (3.70) | 0.299 / 0.370 | bəli |
   Köhnə hədlər yeni modelə tətbiq olunsa paylar ~1 pp sürüşür (Low 31.1%, High 10.3%) — band tərifləri praktik olaraq sabitdir. Ayrılma (High/Low)
   20.8 (baseline 19.9). Variantlar və cost sensitivity (FN:FP 2…10, FƏRZİYYƏ): reports/oof_xgb-frozenv2-20261202-c0b4bb4.json.
5. **Holdout:** PENDING D2 (holdout not opened) — ROC/PR-AUC + CI, Brier, ECE (≤0.005 hədəfi), reliability, band payları/defolt (dondurulmuş
   hədlərlə), confusion, cost, subgroup holdout.
6. **SHAP (train sətirləri, 5000 nümunə, seed 42; xam model log-odds; XGBoost pred_contribs = TreeSHAP, additivlik xətası 2e-5,
   ShapExplainer ilə 20 sətirdə fərq 0.0):** top: ft_ext_source_mean 0.278, ext_source_1 0.111, ft_credit_term 0.108, ft_credit_goods_ratio 0.098,
   amt_annuity 0.095, ext_source_3 0.085, name_education_type 0.082, ext_source_2 0.082, ft_ext_source_min 0.068, ft_ext_source_prod 0.065,
   **bureauac_active_util 0.062 (#11, ən güclü v2)**, own_car_age 0.059 … (top-30: reports/shap_proxy_xgb-frozenv2-20261202-c0b4bb4.json).
   Qrup payı (Σ mean|SHAP|): v1 56.2%, ft_ 24.4%, bureauac_ 6.7%, w_ 6.6%, prevst_ 5.2%, trend_ 0.9% → v2 cəmi 19.5%.
   Qeyd: bu sətirlər final fit-də iştirak edib (in-sample davranış); holdout SHAP D2-də. SHAP model davranışıdır, səbəb-nəticə sübutu deyil.
7. **Müstəqil leakage baxışı:** şübhəli dominant feature YOXDUR (top-1 payı 6.8%; OOF AUC 0.791 gözlənilən aralıqda). v2 sütunları
   müraciət tarixinə nisbi pəncərələrdir (MONTHS_BALANCE / DAYS_* < 0: w_ 3/6/12 ay, prevst_ əvvəlki müraciətlər, bureauac_ bureau snapshot);
   heç biri TARGET-dən və ya müraciətdən sonrakı hadisədən törəmir (kod: src/data/aggregate_v2.py, 02 sahibliyində). Qalıq risk: bureau
   CREDIT_ACTIVE statusu və DAYS_CREDIT_UPDATE snapshot-ının dəqiq tarixi data-dan sübut oluna bilməz (evristik).
8. **Drift riskləri (açıq):** (a) prevst_: train-də "əvvəlki müraciət yoxdur" payı 5.35% (role=train 5.49%) vs test 1.94% — bu hal NaN deyil,
   cnt=0 ilə kodlanır (train-də prevst_ sütunları 100% doludur) → serving 0 verməlidir, NaN yox. (b) Adversarial AUC 0.92 (annuity/bb-siz
   feature pool) — qalıq train/test sürüşməsi izolə edilməyib; holdout train-dən götürüldüyü üçün bunu ölçmür. `bureau_days_credit_enddate_max`
   (SHAP #24) adversarial top-5 drift sütunudur (gain 0.049, univariat AUC 0.511). (c) Latency: 3178 ağac (baseline 900) — 06 üçün.
9. **Subgroup / fairness (OOF):** reports/subgroups_xgb-frozenv2-20261202-c0b4bb4_oof.md (baseline müqayisəsi + proxy). Kalibrasiya bütün
   böyük qruplarda saxlanılır; AUC demək olar bütün qruplarda +0.003…+0.011 artır. Açıq deyilir: yaş High-pay yayılması **azca genişlənir**
   (15.1 → 15.4 pp; <30 17.9→18.1%, 60+ 2.8→2.7%), təhsil (9.3 → 9.8 pp), peşə üzrə AUC yayılması 7.8 → 9.1 pp (Secretaries n=1047 AUC 0.712,
   −0.006). Gender (yalnız audit) və region yayılması bir az daralır. v2 proxy gücü zəifdir (v2-only HistGB: gender AUC 0.64, yaş R² 0.18; v1
   blok: 0.90 / ~1.0 — yaş artıq feature-dır, decisions/0002). Statistik audit, ədalətlilik sübutu deyil.
10. **Məhdudiyyətlər:** zaman sütunu yoxdur; hədlər fərziyyədir; cost nisbəti fərziyyədir; holdout təkrar istifadəsi mülayim optimizm riski (0005);
   sistem qərar DƏSTƏYİDİR, avtomatik təsdiq/rədd yoxdur; yalnız demo/prototip (0004).
