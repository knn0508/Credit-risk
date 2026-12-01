"""Removal (--drop) qrupları (A9). Hamısı "unmeasured": AUC təsiri yalnız OOF ablation-dan sonra iddia olunur.
Struktur qrupları qayda ilə, data-driven qruplar docs/features/selection-analysis.md-dəki bir dəfəlik analizdən
(CPU XGBoost, train-hissə fold-0 train alt-hissəsi, seed 42, gain; notebooks/eda/selection_analysis.py) STATİK yazılıb.
İstifadə: python -m src.models.benchmark --models xgb --drop $(python -m src.features.removal_groups <qrup>)
Qrup sütunları cari 242-feature setdə mövcuddur (use_ft=true, drift prefiksləri xaric); code_gender heç bir qrupda yoxdur.
"""
import sys

DOCS = [f"flag_document_{i}" for i in range(2, 22)]
HOUSING_BASES = ["apartments", "basementarea", "years_beginexpluatation", "years_build", "commonarea", "elevators",
                 "entrances", "floorsmax", "floorsmin", "landarea", "livingapartments", "livingarea",
                 "nonlivingapartments", "nonlivingarea"]

# --- struktur qrupları ---
STRUCTURAL = {
    # flag_document_3 saxlanır (gain rank 110, gain_share 0.18%); qalan 19-un hamısı rank>=193 və ya 0 split
    "drop_docs_keep_3": [c for c in DOCS if c != "flag_document_3"],
    # avg/mode/medi üçlüklərindən yalnız _avg qalır (14 üçlük; kateqorial *_mode və totalarea_mode toxunulmur)
    "drop_housing_mode_medi": [f"{b}_{s}" for b in HOUSING_BASES for s in ("mode", "medi")],
    "drop_housing_medi": [f"{b}_medi" for b in HOUSING_BASES],
    # ft_ yaş/staj/qeydiyyat/id ilə raw days_* Spearman |rho|=1.0 (monoton çevirmə); raw-lar çıxır, ft_ qalır
    "drop_raw_days_dups": ["days_birth", "days_registration", "days_employed", "days_id_publish"],
    # ft_ext_source_min/prod ext_source_1..3-dən törəmədir (raw cütlərin |rho| 0.10-0.22); təkrar siqnal testi
    "drop_ext_min_prod": ["ft_ext_source_min", "ft_ext_source_prod"],
}

# --- data-driven (statik snapshot; bir fit, bir seed -> xəbərdarlıq: importance qeyri-sabit ola bilər) ---
DATA_DRIVEN = {
    "drop_zero_gain": [
    'amt_req_credit_bureau_day', 'bureau_has_history', 'credit_card_balance_has_history',
    'credit_card_balance_sk_id_prev_nunique', 'flag_cont_mobile', 'flag_document_10', 'flag_document_11',
    'flag_document_12', 'flag_document_13', 'flag_document_14', 'flag_document_15', 'flag_document_16',
    'flag_document_17', 'flag_document_18', 'flag_document_19', 'flag_document_2', 'flag_document_20',
    'flag_document_21', 'flag_document_4', 'flag_document_5', 'flag_document_7', 'flag_document_9',
    'flag_emp_phone', 'flag_mobil', 'installments_payments_has_history', 'live_region_not_work_region',
    'pos_cash_balance_has_history', 'previous_application_has_history', 'reg_region_not_work_region',
    ],
    "drop_bottom10pct_gain": [
    'amt_req_credit_bureau_day', 'bureau_has_history', 'credit_card_balance_has_history',
    'credit_card_balance_sk_id_prev_nunique', 'flag_cont_mobile', 'flag_document_10', 'flag_document_11',
    'flag_document_12', 'flag_document_13', 'flag_document_14', 'flag_document_15', 'flag_document_2',
    'flag_document_21', 'flag_document_4', 'flag_document_5', 'flag_document_7', 'flag_document_9',
    'flag_emp_phone', 'flag_mobil', 'installments_payments_has_history', 'live_region_not_work_region',
    'pos_cash_balance_has_history', 'previous_application_has_history', 'reg_region_not_work_region',
    ],
    "drop_bottom25pct_gain": [
    'amt_req_credit_bureau_day', 'amt_req_credit_bureau_hour', 'amt_req_credit_bureau_week',
    'bureau_cnt_credit_prolong_max', 'bureau_cnt_credit_prolong_sum', 'bureau_credit_day_overdue_max',
    'bureau_credit_day_overdue_mean', 'bureau_has_history', 'bureau_has_overdue_sum',
    'credit_card_balance_has_history', 'credit_card_balance_sk_dpd_def_max',
    'credit_card_balance_sk_dpd_def_mean', 'credit_card_balance_sk_dpd_max',
    'credit_card_balance_sk_dpd_mean', 'credit_card_balance_sk_id_prev_nunique', 'days_employed_is_anomalous',
    'elevators_mode', 'emergencystate_mode', 'flag_cont_mobile', 'flag_document_10', 'flag_document_11',
    'flag_document_12', 'flag_document_13', 'flag_document_14', 'flag_document_15', 'flag_document_16',
    'flag_document_17', 'flag_document_18', 'flag_document_19', 'flag_document_2', 'flag_document_20',
    'flag_document_21', 'flag_document_4', 'flag_document_5', 'flag_document_6', 'flag_document_7',
    'flag_document_8', 'flag_document_9', 'flag_email', 'flag_emp_phone', 'flag_mobil', 'flag_own_realty',
    'flag_phone', 'floorsmax_mode', 'floorsmin_avg', 'floorsmin_medi', 'floorsmin_mode', 'fondkapremont_mode',
    'ft_bureau_overdue_credit_ratio', 'housetype_mode', 'installments_payments_has_history',
    'live_city_not_work_city', 'live_region_not_work_region', 'name_type_suite',
    'pos_cash_balance_cnt_instalment_future_min', 'pos_cash_balance_has_history',
    'previous_application_has_history', 'reg_city_not_work_city', 'reg_region_not_live_region',
    'reg_region_not_work_region',
    ],
    "drop_bottom40pct_gain": [
    'amt_req_credit_bureau_day', 'amt_req_credit_bureau_hour', 'amt_req_credit_bureau_mon',
    'amt_req_credit_bureau_qrt', 'amt_req_credit_bureau_week', 'bureau_amt_credit_sum_overdue_max',
    'bureau_amt_credit_sum_overdue_sum', 'bureau_cnt_credit_prolong_max', 'bureau_cnt_credit_prolong_sum',
    'bureau_credit_day_overdue_max', 'bureau_credit_day_overdue_mean', 'bureau_credit_type_nunique',
    'bureau_has_history', 'bureau_has_overdue_sum', 'cnt_children', 'cnt_fam_members', 'commonarea_avg',
    'commonarea_mode', 'credit_card_balance_amt_credit_limit_actual_max', 'credit_card_balance_has_history',
    'credit_card_balance_sk_dpd_def_max', 'credit_card_balance_sk_dpd_def_mean',
    'credit_card_balance_sk_dpd_max', 'credit_card_balance_sk_dpd_mean',
    'credit_card_balance_sk_id_prev_count', 'credit_card_balance_sk_id_prev_nunique',
    'days_employed_is_anomalous', 'elevators_avg', 'elevators_medi', 'elevators_mode', 'emergencystate_mode',
    'entrances_avg', 'entrances_medi', 'entrances_mode', 'flag_cont_mobile', 'flag_document_10',
    'flag_document_11', 'flag_document_12', 'flag_document_13', 'flag_document_14', 'flag_document_15',
    'flag_document_16', 'flag_document_17', 'flag_document_18', 'flag_document_19', 'flag_document_2',
    'flag_document_20', 'flag_document_21', 'flag_document_4', 'flag_document_5', 'flag_document_6',
    'flag_document_7', 'flag_document_8', 'flag_document_9', 'flag_email', 'flag_emp_phone', 'flag_mobil',
    'flag_own_car', 'flag_own_realty', 'flag_phone', 'floorsmax_avg', 'floorsmax_medi', 'floorsmax_mode',
    'floorsmin_avg', 'floorsmin_medi', 'floorsmin_mode', 'fondkapremont_mode',
    'ft_bureau_overdue_credit_ratio', 'housetype_mode', 'installments_payments_has_history',
    'installments_payments_sk_id_prev_nunique', 'live_city_not_work_city', 'live_region_not_work_region',
    'livingapartments_avg', 'livingapartments_medi', 'livingapartments_mode', 'livingarea_mode',
    'name_housing_type', 'name_type_suite', 'nonlivingapartments_avg', 'nonlivingapartments_medi',
    'nonlivingapartments_mode', 'nonlivingarea_mode', 'pos_cash_balance_cnt_instalment_future_min',
    'pos_cash_balance_has_history', 'pos_cash_balance_sk_dpd_def_max', 'pos_cash_balance_sk_dpd_max',
    'previous_application_approved_sum', 'previous_application_canceled_sum',
    'previous_application_has_history', 'reg_city_not_work_city', 'reg_region_not_live_region',
    'reg_region_not_work_region', 'wallsmaterial_mode', 'years_build_avg', 'years_build_medi',
    'years_build_mode',
    ],
    "drop_corr099_lowgain": [
    'apartments_avg', 'basementarea_avg', 'bureau_amt_credit_sum_overdue_sum',
    'bureau_cnt_credit_prolong_max', 'bureau_credit_day_overdue_max', 'bureau_has_overdue_sum',
    'commonarea_avg', 'credit_card_balance_amt_receivable_principal_max',
    'credit_card_balance_amt_receivable_principal_mean', 'credit_card_balance_has_history',
    'credit_card_balance_sk_dpd_def_max', 'credit_card_balance_sk_dpd_max',
    'credit_card_balance_sk_id_prev_count', 'days_birth', 'elevators_avg', 'entrances_medi', 'flag_emp_phone',
    'floorsmax_medi', 'floorsmin_medi', 'ft_bureau_overdue_credit_ratio', 'ft_days_registration_years',
    'ft_employed_years', 'ft_id_publish_years', 'installments_payments_amt_instalment_sum', 'landarea_avg',
    'livingapartments_medi', 'livingarea_avg', 'obs_30_cnt_social_circle', 'pos_cash_balance_sk_dpd_def_max',
    'pos_cash_balance_sk_dpd_max', 'previous_application_amt_application_max', 'years_beginexpluatation_avg',
    'years_build_avg',
    ],
    "drop_corr095_lowgain": [
    'amt_credit', 'apartments_avg', 'apartments_medi', 'basementarea_avg', 'basementarea_medi',
    'bureau_amt_credit_sum_debt_sum', 'bureau_amt_credit_sum_overdue_sum', 'bureau_cnt_credit_prolong_max',
    'bureau_credit_day_overdue_max', 'bureau_has_overdue_sum', 'commonarea_avg', 'commonarea_mode',
    'credit_card_balance_amt_receivable_principal_max', 'credit_card_balance_amt_receivable_principal_mean',
    'credit_card_balance_has_history', 'credit_card_balance_sk_dpd_def_max', 'credit_card_balance_sk_dpd_max',
    'credit_card_balance_sk_id_prev_count', 'days_birth', 'elevators_avg', 'elevators_mode', 'entrances_medi',
    'entrances_mode', 'flag_emp_phone', 'floorsmax_medi', 'floorsmax_mode', 'floorsmin_medi',
    'floorsmin_mode', 'ft_bureau_overdue_credit_ratio', 'ft_days_registration_years', 'ft_employed_age_ratio',
    'ft_employed_years', 'ft_id_publish_years', 'installments_payments_amt_instalment_mean',
    'installments_payments_amt_instalment_sum', 'installments_payments_amt_unpaid_sum',
    'installments_payments_sk_id_prev_nunique', 'landarea_avg', 'landarea_mode', 'livingapartments_avg',
    'livingapartments_medi', 'livingapartments_mode', 'livingarea_avg', 'livingarea_mode',
    'nonlivingapartments_medi', 'nonlivingarea_avg', 'obs_30_cnt_social_circle',
    'pos_cash_balance_sk_dpd_def_max', 'pos_cash_balance_sk_dpd_max',
    'previous_application_amt_application_max', 'previous_application_amt_credit_sum',
    'previous_application_amt_down_payment_mean', 'previous_application_amt_goods_price_max',
    'previous_application_refused_sum', 'region_rating_client', 'years_beginexpluatation_avg',
    'years_beginexpluatation_mode', 'years_build_avg', 'years_build_medi', 'years_build_mode',
    ],
}

REMOVAL_GROUPS = {**STRUCTURAL, **DATA_DRIVEN}


def removal_columns(*names) -> list:
    """Bir neçə qrupun birləşməsi, təkrarsız, sıra qorunur."""
    out = []
    for n in names:
        if n not in REMOVAL_GROUPS:
            raise ValueError(f"naməlum removal qrupu: {n}; mümkün: {sorted(REMOVAL_GROUPS)}")
        out += [c for c in REMOVAL_GROUPS[n] if c not in out]
    return out


if __name__ == "__main__":  # shell-də: --drop $(python -m src.features.removal_groups drop_zero_gain)
    print(" ".join(removal_columns(*sys.argv[1:])))
