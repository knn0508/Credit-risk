# Validation report — xgb-frozenv2-20261202-c0b4bb4
Protokol: reports/evaluation-protocol.md, decisions/0001, 0005, 0007. Kalibrasiya və hədlər train-OOF-da (246 008) seçilib və holdout açılmazdan
ƏVVƏL dondurulub (reports/frozen_d2_xgb-frozenv2-20261202-c0b4bb4.json, commit 4dbe41d; calibrator/model sha256 runner-də yoxlanılıb).
**Holdout (61 503) əvvəllər baseline `xgb-20261124-a9b6c81` / `xgb-20261125-e5bb45f` üçün açılıb; bu namizəd üçün bir dəfə açılıb (D2, istifadəçi
təsdiqi Agent 01 vasitəsilə).** Holdout nəticəsinə görə heç nə dəyişdirilməyib. application_test istifadə olunmayıb.
Kod yoxlaması holdout-dan əvvəl 6000 TRAIN sətirində dry-run ilə edilib; holdout run bir dəfə, qəzasız işləyib.
Train: GPU (cuda, NVIDIA GeForce RTX 4060 Laptop), inference CPU (GPU/CPU bit-dəqiq deyil: max|cpu−gpu| 1.5e-6, 2000 sətir).

1. **Xülasə: VALIDATED (texniki; approve edilməyib, biznes təsdiqi pending).** Holdout ROC-AUC **0.7946** (95% CI 0.7882–0.8012), PR-AUC **0.2995**
   (baza 0.0807), Brier **0.06504**, ECE **0.0022** (≤0.005 ✓). Baseline e5bb45f holdout: 0.7900 (0.7832–0.7969) / 0.2904 / 0.06549 / 0.0021 →
   ΔAUC +0.0047, ΔPR +0.0091, Brier −0.00045, ECE praktik eyni. CI-lər üst-üstə düşür (eyni holdout üzrə cütləşmiş test edilməyib).
   OOF 0.7911/0.2843 ilə uyğundur (holdout bir az yuxarı) — overfit əlaməti yoxdur.
2. **Model və seçim:** tək tuned XGBoost (Optuna trial41, 3178 ağac, depth 6), 354 feature = v1 + 23 ft_ + 114 v2 (w_ 57, trend_ 9, prevst_ 25, bureauac_ 23).
   Xaric: code_gender (0002), bureau_balance törəmələri (0003), bureau annuity (0007). Seçim OOF-da çoxlu cəhdlə (Optuna ~96 trial + C1 ensemble müqayisəsi)
   → OOF mülayim optimistikdir; holdout təkrar istifadəsi (0005) də mülayim optimizm riski daşıyır.
3. **Kalibrasiya:** OOF CV: raw 0.065687/0.00295, **Platt 0.065686/0.00290 (seçildi, min Brier)**, isotonic 0.065712/0.00037. Holdout: raw Brier 0.06504 /
   ECE 0.0028 → Platt 0.06504 / 0.0022. Reliability (holdout, 10 quantile bin) desil üzrə |fərq| ≤ 0.005; ən aşağı desil 0.0092 vs 0.0067 (kiçik artıq qiymət).
4. **Risk bandı (dondurulmuş hədlər, fərziyyə):**
   | hədlər | Low pay / defolt | Medium pay / defolt | High pay / defolt (lift) | High prec / recall | monoton |
   |---|---|---|---|---|---|
   | **əsas 0.026554 / 0.194462** (holdout) | 30.0% / 1.50% | 60.0% / 7.43% | 9.99% / 31.7% (3.93) | 0.317 / 0.392 | bəli |
   | ikinci (köhnə) 0.027421 / 0.191471 (holdout) | 31.1% / 1.54% | 58.7% / 7.45% | 10.2% / 31.5% (3.90) | — | bəli |
   | əsas, OOF | 30.0% / 1.47% | 60.0% / 7.64% | 10.0% / 30.5% (3.77) | 0.305 / 0.377 | bəli |
   | baseline e5bb45f holdout (0.0274/0.1915) | 30.0% / 1.53% | 60.1% / 7.60% | 9.89% / 30.8% (3.81) | 0.308 / 0.377 | bəli |
   High=müsbət confusion (əsas): TP 1947, FP 4197, FN 3018, TN 52 341. Band payları OOF ilə sabitdir.
5. **Cost sensitivity (FƏRZİYYƏ, FN:FP 2…10):** reports/holdout_xgb-frozenv2-20261202-c0b4bb4.json → cost_sensitivity_ASSUMPTION (məs. 5:1-də optimal hədd 0.174,
   "heç kimi işarələmə"yə nisbətən qənaət 23%). Real xərc nisbəti biznes tərəfindən verilməlidir.
6. **Subgroup audit (holdout):** reports/subgroups_xgb-frozenv2-20261202-c0b4bb4_holdout.md (8 qrup + baseline holdout ilə müqayisə; baseline faylı oxunub,
   yenidən işlədilməyib). Kalibrasiya: n≥1000 qruplarda |gap| ≤ 0.017 (Separated −0.011, M −0.0086, occupation max 0.017) — baseline ilə eyni səviyyə.
   AUC demək olar bütün qruplarda yüksəlir. **Açıq deyilir — genişlənmə:** yaş High-pay yayılması 14.1 → 15.0 pp (<30: 17.2 → 17.8%, 60+: 3.1 → 2.8%);
   OOF-da da eyni istiqamət (15.1 → 15.4). Bu, <30 defolt dərəcəsinin (11.3% vs 60+ 5.0%) izlənməsidir, kalibrasiya yaş qruplarında |gap| ≤ 0.002;
   lakin biznes/hüquqi baxış tələb edir. Təhsil və ailə vəziyyəti yayılması +0.05/+0.2 pp (praktik eyni); gender (yalnız audit) 4.3 → 4.1 pp, region
   13.9 → 13.5 pp, peşə AUC yayılması 8.1 → 7.4 pp (daralıb; OOF-da isə 7.8 → 9.1 genişlənmişdi — kiçik qrup səsi). v2 feature-ları zəif proksidir
   (D4: v2-only gender AUC 0.64, yaş R² 0.18). Statistik audit, ədalətlilik sübutu deyil.
7. **SHAP (holdout 5000 nümunə, CPU TreeSHAP, log-odds, xam model):** ft_ext_source_mean 0.282, ext_source_1 0.112, ft_credit_term 0.108, ft_credit_goods_ratio 0.101,
   amt_annuity 0.094, ext_source_3, ext_source_2, name_education_type, ft_ext_source_min, ft_ext_source_prod, bureauac_active_util (#11), own_car_age.
   Qrup payı: v1 56.2%, ft_ 24.4%, bureauac_ 6.7%, w_ 6.6%, prevst_ 5.2%, trend_ 0.9% — train SHAP ilə eyni. ext_source_* / ft_ext_source_* korrelyasiyalıdır.
   SHAP model davranışıdır, səbəb-nəticə sübutu deyil.
8. **Müstəqil leakage baxışı:** şübhəli dominant feature yoxdur (top-1 payı ~7%); v2 aqreqatları DAYS_*/MONTHS_BALANCE ≤ 0 filtrlidir (src/data/aggregate_v2.py);
   holdout AUC OOF-dan yalnız +0.0035 fərqlidir. Evristik qalıq risk: bureau CREDIT_ACTIVE snapshot tarixi.
9. **Məhdudiyyətlər və risklər:**
   (a) Drift: adversarial AUC 0.92 (annuity/bb-siz pool) — qalıq train/test sürüşməsi; holdout train-dən götürüldüyü üçün bunu ölçmür.
   `bureau_days_credit_enddate_max` (SHAP #24) adversarial top-5 drift sütunudur.
   (b) prevst_ əhatəsi: "əvvəlki müraciət yoxdur" train 5.35% vs test 1.94%; train-də cnt=0 kimi kodlanır (NaN deyil) → serving 0 verməlidir.
   (c) Zaman sütunu yoxdur → zaman əsaslı validasiya mümkün deyil.
   (d) Hədlər və FN:FP nisbəti fərziyyədir (risk_policy approved_provisional, business_approval pending).
   (e) OOF optimizmi (~96 trial Optuna + ensemble seçimi) və holdout təkrar istifadəsi (0005).
   (f) GPU-da train: GPU/CPU proqnozu bit-dəqiq deyil (~1e-6).
   (g) Latency: 3178 ağac (baseline 900) → ~3.5× inference xərci; 06 yoxlamalıdır.
   (h) Sistem qərar DƏSTƏYİDİR, avtomatik təsdiq/rədd yoxdur; yalnız demo/prototip (0004).
10. **Bundle statusu:** `scripts/approve_bundle.py` (--approved-by OLMADAN) → metadata validation_status=validated, calibrated=true, risk_policy.json
   (0.026554/0.194462, approved_provisional, business_approval pending). Approve (approved_by) Agent 01/insan qərarıdır.
