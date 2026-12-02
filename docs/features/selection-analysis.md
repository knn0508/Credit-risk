# Feature selection analizi (A9) — CPU, bir fit, AUC iddiası YOXDUR
Skript: `notebooks/eda/selection_analysis.py` (cwd = worktree; n_jobs=4; GPU istifadə olunmayıb). Çıxış: `docs/features/selection_importance.csv` (242 sətir), `docs/features/selection_corr_pairs.csv` (|rho|>=0.90, 149 cüt).

## Metod (leakage-free)
- Feature matrisi = cari baza (`load_xy`, use_ft=true, drift prefiksləri və code_gender xaric): 242 feature.
- Split: `protocol.make_split` (seed 42), yalnız train hissəsi (246 008 sətir; holdout və application_test istifadə olunmayıb). Importance: bu hissənin CV fold-0 train alt-hissəsində (196 806 sətir) CPU XGBoost (`model_params.xgb`: depth 5, lr 0.05, 900 ağac, colsample 0.3), `total_gain` payı. Sıralama 05-in SHAP hesabatı ilə (validation_report_xgb-20261124-a9b6c81.md) uyğundur: ft_ext_source_mean birinci.
- Korrelyasiya: train hissədən 50 000 sətirlik nümunədə Spearman. NaN-lı və 0-şişkin sütunlarda |rho| şişə bilər.
- Məhdudiyyət: bir fit, bir seed, bir fold; gain korrelyasiyalı feature-lar arasında bölünür, aşağı gain "lazımsız" demək deyil. Bütün təkliflər "unmeasured".

## Nəticələr (ölçülmüş)
- Top 20 feature ümumi gain-in 52.7%-i, top 50 -> 73.9%, top 100 -> 91.0%, top 150 -> 97.8%.
- Top: ft_ext_source_mean 15.9%, ft_ext_source_prod 4.2%, ft_ext_source_min 3.9%, ext_source_2 3.4%, ext_source_3 3.2%, ft_credit_term 2.8%, ext_source_1 2.0%, ft_credit_goods_ratio 2.0%.
- 23 ft_ feature-ın cəmi gain payı 39.9%. Mənbə üzrə: bureau_ 9.9% (27 sütun), previous_application_ 9.1% (25), installments_ 8.1% (15), pos_cash_ 4.6% (14), credit_card_ 2.4% (18).
- 29 feature-da 0 split: 17 flag_document_*, flag_mobil, flag_cont_mobile, flag_emp_phone, live_region_not_work_region, reg_region_not_work_region, amt_req_credit_bureau_day, 5 `*_has_history` və credit_card_balance_sk_id_prev_nunique (dəqiq siyahı: drop_zero_gain). `*_has_history` semantik bayraqdır; ağac onları NaN-patterninden də çıxara bilər.
- flag_document_*: yalnız flag_document_3 əhəmiyyətlidir (rank 110, 0.18%); 8 (rank 193, 0.020%) və 6 (rank 196, 0.015%) cüzi; qalan 17-də 0 split.
- avg/mode/medi: üçlüklərin payı yaxındır (cəm: _avg 1.28%, _mode 1.32% (kateqorial daxil deyil), _medi 1.36%); housing sütunları arasında 68 cüt |rho|>=0.90.
- ext_source: raw cütlər arası |rho| 0.10-0.22; amma ft_ext_source_mean/min/prod onlardan törəmədir və 2-ci/3-cü yerdədirlər, silmək riskli, ablation tələb edir.
- Dəqiq monoton dublikatlar (|rho|=1.0): days_birth~ft_age_years, days_registration~ft_days_registration_years, days_employed~ft_employed_years, days_id_publish~ft_id_publish_years; bureau_amt_credit_sum_overdue_sum~_overdue_max~ft_bureau_overdue_credit_ratio; bureau_cnt_credit_prolong_sum~_max; previous_application_amt_application_max~amt_goods_price_max; flag_emp_phone~days_employed_is_anomalous (0.9998).

## Removal qrupları (`src/features/removal_groups.py`; hamısı "unmeasured"; `--drop` ilə)
| Qrup | Sütun | Məzmun | Əsas |
|---|---|---|---|
| drop_docs_keep_3 | 19 | flag_document_* (3-dən başqa) | struktur; 17-də 0 split |
| drop_housing_mode_medi | 28 | 14 _mode + 14 _medi (rəqəmsal; _avg qalır) | struktur üçlük |
| drop_housing_medi | 14 | yalnız _medi | yumşaq variant |
| drop_raw_days_dups | 4 | days_birth, days_registration, days_employed, days_id_publish (ft_ qalır) | |rho|=1.0 |
| drop_ext_min_prod | 2 | ft_ext_source_min, ft_ext_source_prod | redundansiya testi (riskli) |
| drop_zero_gain | 29 | 0 split olan feature-lar | gain |
| drop_bottom10pct_gain | 24 | ən aşağı 10% (cəm gain payı 0.0%) | gain |
| drop_bottom25pct_gain | 60 | ən aşağı 25% (cəm 0.42%) | gain |
| drop_bottom40pct_gain | 97 | ən aşağı 40% (cəm 2.60%) | gain |
| drop_corr099_lowgain | 33 | |rho|>=0.99 cütlərdən aşağı gain-li | greedy |
| drop_corr095_lowgain | 60 | |rho|>=0.95 cütlərdən aşağı gain-li | greedy |

Tövsiyə sırası: drop_zero_gain, drop_docs_keep_3, drop_housing_mode_medi, drop_raw_days_dups, drop_corr099_lowgain, bottom25; yalnız əvvəlkilər zərər verməsə bottom40 / corr095. "Sadələşdirmə qalibi": ROC-AUC və PR-AUC azalması fold std (~0.001) daxilində və feature sayı azalır (OOF, improvement-log protokolu). Birləşmə: `removal_columns("a", "b")`.
Proksi qeydi: heç bir qrup ft_age_years-i silmir (yalnız raw days_birth dublikatını); code_gender heç bir qrupda yoxdur.
