"""Namizəd feature qrupları (improvement run, A8). Defolt: HEÇ BİRİ aktiv deyil -> cari 23 ft_ və canlı bundle dəyişmir.

Stateless: fit heç nə öyrənmir (çəkilər a priori sabitdir), TARGET istifadə olunmur, yalnız müraciət anı məlumatı
-> train/inference eyni kod, leakage riski yoxdur. NaN siyasəti application_features ilə eynidir:
məxrəc<=0 -> NaN, mənbə NaN -> nəticə NaN (0 ilə doldurulmur), inf yaranmır.
Baza kəmiyyətlər (yaş, staj, ext mean/min) ApplicationFeatures-dən götürülür (eyni kod, təkrar məntiq yoxdur).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .application_features import EXT, ApplicationFeatures, _ratio

# A priori sabit çəkilər (ext_source_1/2/3). Datadan öyrənilmir; mövcud olanlar üzrə yenidən normallaşdırılır.
EXT_WEIGHTS = {"ext_source_1": 2.0, "ext_source_2": 3.0, "ext_source_3": 4.0}

FEATURE_GROUPS = {
    "ext_weighted": ["ft_ext_weighted_mean", "ft_ext_source_std", "ft_ext_source_max"],
    "ext_x_age": ["ft_ext_mean_x_age", "ft_ext_min_x_age"],
    "ext_x_tenure": ["ft_ext_mean_x_employed_years", "ft_ext_mean_x_employed_age_ratio"],
    "ext_x_annuity": ["ft_ext_mean_x_annuity_income", "ft_ext_mean_x_credit_term", "ft_ext_mean_x_credit_income"],
    # monoton dublikatlar (1-credit/goods, 1-12*annuity/income, -days_phone/365.25) ölçülmüş |rho|=1.0 səbəbi ilə ÇIXARILIB
    "extra_ratios": ["ft_annuity_per_person", "ft_credit_per_person", "ft_children_ratio",
                     "ft_annuity_goods_ratio", "ft_credit_goods_gap_income", "ft_income_per_adult"],
}
ALL_GROUPS = list(FEATURE_GROUPS)

# Proksi riski (decisions/0002): 05 audit edir. Qrup -> səbəb
PROXY_RISK = {
    "ext_x_age": "ft_age_years ilə birbaşa hasil -> yaş proksisi güclənir",
    "ext_x_tenure": "staj/yaş nisbəti yaşla korrelyasiyalıdır",
    "extra_ratios": "ft_children_ratio, *_per_person, ft_income_per_adult ailə tərkibi/vəziyyəti proksisidir",
}


def validate_groups(groups):
    groups = list(groups or [])
    bad = [g for g in groups if g not in FEATURE_GROUPS]
    if bad:
        raise ValueError(f"naməlum feature qrupu: {bad}; mümkün: {ALL_GROUPS}")
    return groups


def group_columns(groups) -> list:
    """Seçilmiş qrupların sütunları, registry sırası ilə (giriş sırasından asılı deyil)."""
    sel = set(validate_groups(groups))
    return [c for g in ALL_GROUPS if g in sel for c in FEATURE_GROUPS[g]]


def _weighted_ext(ext: pd.DataFrame) -> pd.Series:
    w = pd.Series(EXT_WEIGHTS)[EXT]
    num = (ext * w).sum(axis=1, skipna=True)
    den = (ext.notna() * w).sum(axis=1)
    return (num / den.where(den > 0)).where(ext.notna().any(axis=1))


class CandidateFeatures(BaseEstimator, TransformerMixin):
    """groups=() -> boş (0 sütun). Qaytarır: yalnız seçilmiş qrupların sütunları, sabit sıra, index saxlanır."""

    def __init__(self, groups=()):
        self.groups = groups

    def fit(self, X, y=None):
        self.groups_ = validate_groups(self.groups)
        self.feature_names_ = group_columns(self.groups_)
        return self

    def get_feature_names_out(self, input_features=None):
        return np.array(group_columns(self.groups), dtype=object)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        groups = validate_groups(self.groups)
        cols = group_columns(groups)
        d = X
        out = pd.DataFrame(index=d.index)
        if not cols:
            return out
        base = ApplicationFeatures().transform(d)
        ext = d[EXT]
        ext_mean, ext_min = base["ft_ext_source_mean"], base["ft_ext_source_min"]
        c = {}
        if "ext_weighted" in groups:
            c["ft_ext_weighted_mean"] = _weighted_ext(ext)
            c["ft_ext_source_std"] = ext.std(axis=1)  # >=2 mövcud dəyər lazım, yoxsa NaN
            c["ft_ext_source_max"] = ext.max(axis=1)
        if "ext_x_age" in groups:
            c["ft_ext_mean_x_age"] = ext_mean * base["ft_age_years"]
            c["ft_ext_min_x_age"] = ext_min * base["ft_age_years"]
        if "ext_x_tenure" in groups:
            c["ft_ext_mean_x_employed_years"] = ext_mean * base["ft_employed_years"]  # anomaliya -> NaN
            c["ft_ext_mean_x_employed_age_ratio"] = ext_mean * base["ft_employed_age_ratio"]
        if "ext_x_annuity" in groups:
            c["ft_ext_mean_x_annuity_income"] = ext_mean * base["ft_annuity_income_ratio"]
            c["ft_ext_mean_x_credit_term"] = ext_mean * base["ft_credit_term"]
            c["ft_ext_mean_x_credit_income"] = ext_mean * base["ft_credit_income_ratio"]
        if "extra_ratios" in groups:
            credit, goods, ann = d["amt_credit"], d["amt_goods_price"], d["amt_annuity"]
            inc, fam = d["amt_income_total"], d["cnt_fam_members"]
            c["ft_annuity_per_person"] = _ratio(ann, fam)
            c["ft_credit_per_person"] = _ratio(credit, fam)
            c["ft_children_ratio"] = _ratio(d["cnt_children"], fam)
            c["ft_annuity_goods_ratio"] = _ratio(ann, goods)
            c["ft_credit_goods_gap_income"] = _ratio(credit - goods, inc)  # kredit-mal fərqi (komissiya/sığorta) gəlirə nisbətdə
            c["ft_income_per_adult"] = _ratio(inc, fam - d["cnt_children"])  # böyüklər<=0 -> NaN
        for k in cols:
            out[k] = c[k]
        return out[cols].astype("float64").replace([np.inf, -np.inf], np.nan)


def add_feature_groups(df: pd.DataFrame, groups) -> pd.DataFrame:
    """Runner üçün (04): df-ə seçilmiş qrupları əlavə edir; groups boşdursa df eynilə qaytarılır."""
    groups = validate_groups(groups)
    if not groups:
        return df
    new = CandidateFeatures(groups).fit(df).transform(df)
    dup = [c for c in new.columns if c in df.columns]
    if dup:
        raise ValueError(f"sütun artıq mövcuddur: {dup}")
    return pd.concat([df, new], axis=1)
