# Yeni aqreqatlardan ft_ feature spesifikasiyası (A10) — SPEC, kod yoxdur
Status: Agent 02-nin yeni aqreqatları hələ yoxdur; sütun adları MƏLUM DEYİL. Bu sənəd naxışları (pattern) və ablation planını təyin edir; real adlar gələndə `<...>` yer tutucuları doldurulur. Heç bir rəqəm ölçülməyib ("not run").

## 0. Ümumi qaydalar (bütün qruplara)
- Giriş: SK_ID_CURR səviyyəsində aqreqat sütunlar (kiçik hərf, 02 prefiksi: `bureau_`, `previous_application_`, `pos_cash_balance_`, `installments_payments_`, `credit_card_balance_`). Yeni feature = `ft_<qrup>_<mənası>`; stateless, `AggregateFeatures` üslubunda; `src/features/candidate_features.py`-dəki `FEATURE_GROUPS` registry-sinə yeni açar kimi əlavə olunur (defolt OFF).
- Leakage: 02 aqreqatı yalnız müraciət anından əvvəlki sətirləri saxlamalıdır (DAYS_* <= 0, MONTHS_BALANCE <= 0; previous_application-da `days_decision` <= 0). Pəncərə (w_*) mənbə tarixindən hesablanır, TARGET istifadə olunmur. 02-dən təsdiq: hər pəncərə sütunu üçün "max(tarix) <= 0" testi.
- Bölmə: `_ratio(a, b) = a / b.where(b > 0)`; b<=0 və ya NaN -> NaN. `inf` yoxdur. Fərq/trend: hər iki tərəf NaN deyilsə hesabla, yoxsa NaN.
- NaN: tarixçəsizlik (`*_has_history == 0`) NaN qalır, 0 ilə doldurulmur (data-contract v1.0 qərar 5). Pəncərədə boşluq ("həmin pəncərədə sətir yox") ilə tarixçəsizlik fərqlənməlidir: 02-dən pəncərə üzrə `count` və ya `has_<pəncərə>` bayrağı tələb olunur; yoxsa ikisi də NaN olur və fərqlənmir.
- bureau_balance törəmələri (`bureau_months_*`, `bureau_dpd_*`, `bureau_has_bb_sum`) decisions/0003 səbəbi ilə (train 35% vs test 100% əhatə) yeni `bureauac_*`/`w_*` feature-larının mənbəyi OLMAMALIDIR; olarsa `excluded_drift_prefixes`-ə əlavə olunmalıdır.
- Ədalət/proksi: bu qruplar kredit tarixçəsi davranışıdır, birbaşa yaş/cins/region proksisi deyil; amma tarixçə uzunluğu (`months_oldest`, `days_credit_min`) yaşla korrelyasiyalıdır -> 05 auditinə qeyd.
- Hər qrup üçün hesabat: (a) gain share, (b) NaN faizi, (c) mövcud xam sütunla |Spearman| (>=0.95 olanlar dublikat sayılır). AUC iddiası yalnız ablation run-dan sonra.

## 1. `w_*` — pəncərə aqreqatları (məs. son 3/6/12/24 ay)
Gözlənilən xam sütunlar (naxış): `<src>_w<N>_<metrik>_<agg>` (installments: `amt_payment_sum`, `amt_instalment_sum`, `days_late_mean`, `is_late_sum`, `count`; credit_card: `amt_balance_mean`, `amt_credit_limit_actual_mean`, `amt_drawings_current_sum`; previous_application: `count`, `refused_sum`).
| Feature | Formul | Qeyd |
|---|---|---|
| ft_w_inst_payment_ratio_w<N> | payment_sum_w<N> / instalment_sum_w<N> | mövcud ft_inst_payment_ratio-nun pəncərəli variantı |
| ft_w_inst_late_share_w<N> | is_late_sum_w<N> / count_w<N> | count>0 |
| ft_w_cc_utilization_w<N> | balance_mean_w<N> / credit_limit_mean_w<N> | mövcud ft_cc_utilization pəncərəli |
| ft_w_cc_drawings_to_limit_w<N> | drawings_sum_w<N> / (credit_limit_mean_w<N> * N) | N = pəncərə uzunluğu (sabit) |
| ft_w_prev_apps_rate_w<N> | prev_count_w<N> / N | müraciət tezliyi |
| ft_w_prev_refused_share_w<N> | refused_sum_w<N> / prev_count_w<N> | |
| ft_w_recent_to_all_<metrik> | <metrik>_w<kiçik> / <metrik>_w<böyük> (və ya all-time) | "son dövrün payı"; böyük pəncərə<=0 -> NaN |
Məhdudiyyət: eyni metrikanın 4 pəncərəsi korrelyasiyalıdır -> əvvəl yalnız qısa (3/6) və uzun (12/24) saxla; aralıqları ablation göstərəndə əlavə et.

## 2. `trend_*` — trend (yaxın vs uzaq dövr)
Mənbə: iki pəncərə (qısa S, uzun L) və ya 02-nin hazır slope/diff sütunu.
| Feature | Formul | Qeyd |
|---|---|---|
| ft_trend_<m>_diff | m_S - m_L | pəncərələr üst-üstə düşürsə diff zəifləyir; 02 pəncərələrin L ⊇ S olub-olmadığını yazmalıdır (ayrılmış dövr verə bilsə daha yaxşı) |
| ft_trend_<m>_ratio | m_S / m_L (m_L>0) | |
| ft_trend_<m>_slope | 02 verirsə: ay üzrə OLS meyli, >=3 müşahidə, yoxsa NaN | 02 `n_obs` tələb olunur |
| ft_trend_late_worsening | 1.0 if days_late_mean_S > days_late_mean_L else 0.0; ikisindən biri NaN -> NaN | float (NaN üçün) |
Metriklər: gecikmə (`days_late`), ödəniş nisbəti, kart balansı/limit, kredit məbləği.

## 3. `prevst_*` — previous_application statusuna görə (approved/refused/canceled/unused)
Gözlənilən xam: `previous_application_<status>_<metrik>_<agg>` (count, amt_credit_sum/mean/max, amt_application_sum/mean, days_decision_max/min, rate_down_payment_mean).
| Feature | Formul | Qeyd |
|---|---|---|
| ft_prevst_<status>_share | <status>_count / total_count | refused üçün mövcud `previous_application_refused_mean` ilə dublikatdır; yalnız canceled/unused üçün mənalıdır |
| ft_prevst_approved_credit_ratio | approved_amt_credit_sum / approved_amt_application_sum | qismən təsdiq dərəcəsi |
| ft_prevst_new_to_approved_max | amt_credit / approved_amt_credit_max | mövcud ft_new_credit_to_prev_credit_max (bütün statuslar) ilə müqayisə |
| ft_prevst_last_refused_years | -refused_days_decision_max / 365.25 | rədd yoxdursa NaN; müsbət dəyər leakage kimi yoxlanır |
| ft_prevst_refused_recent_flag | 1.0 if last_refused_years <= 1 else 0.0 | NaN -> NaN |
| ft_prevst_approved_down_payment_rate | approved_rate_down_payment_mean | birbaşa aqreqat, ratio lazım deyil |
Diqqət: statuslar yalnız cari müraciətdən əvvəlki sətirlərdən (`days_decision <= 0`) gəlməlidir.

## 4. `bureauac_*` — bureau aktiv vs bağlı kreditlər
Gözlənilən xam: `bureau_active_<metrik>_<agg>` / `bureau_closed_<metrik>_<agg>` (count, amt_credit_sum, amt_credit_sum_debt, amt_credit_sum_overdue, days_credit_*, credit_day_overdue_max).
| Feature | Formul | Qeyd |
|---|---|---|
| ft_bureauac_active_debt_ratio | active_amt_credit_sum_debt / active_amt_credit_sum | mövcud ft_bureau_debt_credit_ratio-nun yalnız-aktiv variantı |
| ft_bureauac_active_overdue_ratio | active_amt_credit_sum_overdue / active_amt_credit_sum | |
| ft_bureauac_active_share | active_count / (active_count + closed_count) | mövcud `bureau_active_mean` ilə dublikat ola bilər |
| ft_bureauac_closed_overdue_flag | 1.0 if closed_credit_day_overdue_max > 0 else 0.0 | bağlı kredit yoxdursa NaN |
| ft_bureauac_new_credit_to_active_debt | amt_credit / active_amt_credit_sum_debt | debt>0 |
| ft_bureauac_active_to_closed_count | active_count / closed_count | closed<=0 -> NaN |
| ft_bureauac_active_term_left_months | active_days_credit_enddate_max / 30.4 | mənfi dəyər (bitmiş) kəsilmir |

## 5. Group-by-group ablation planı (hamısı "not run")
Protokol: seed 42, 80/20 split, 5-fold OOF (train hissəsi), device cuda (04, tək job), baza = B0 (242 feature, 0.7869 / 0.2768). Holdout YOX.
1. Hər qrup ayrıca: baza + qrup (config `feature_groups: [<qrup>]`, bax 03-to-04-ablation-plan.md). Qəbul: dROC-AUC >= +0.001 və ya dPR-AUC >= +0.003, digəri pisləşmədən; fold std (~0.001) daxilində fərq "inconclusive".
2. Qəbul olunan qrupda alt-qrup ablation (məs. w: yalnız qısa pəncərələr / yalnız installments); gain share < 0.05% olanlar çıxarılır.
3. Qəbul olunan qrupların birləşməsi; sonra A9 removal qrupları ilə təkrar (dublikatlar silinir).
4. Hər run üçün qeyd: feature sayı, NaN faizləri, |rho|>=0.95 dublikatlar, gain/SHAP top-20, proksi qeydi.
5. Sıra: bureauac -> prevst -> w -> trend (trend w-dən asılıdır; w rədd olunarsa trend yalnız 02-nin hazır diff/slope sütunları ilə).
Qərar yalnız OOF-dur; D2 holdout qabağı sərt gate qaydası pozulmur.

## 6. 02-dən tələblər
- Hər qrup üçün sütun lüğəti + `has_`/count bayraqları + NaN siyasəti; pəncərə vahidi (gün/ay) və L ⊇ S məlumatı.
- Train vs test əhatə müqayisəsi (decisions/0003 kimi): əhatə fərqi böyükdürsə drift prefiksi namizədi.
