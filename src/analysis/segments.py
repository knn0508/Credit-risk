"""Unsupervised portfolio segmentation (analysis only).

Segments describe WHO is in each risk band; segments describe; the calibrated PD decides.
No cluster ID or unsupervised output enters risk scoring, thresholds, or API schemas.

CLI usage:
    python -m src.analysis.segments [--tag frozenv2]
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any, Sequence

import duckdb
import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from api.ensemble import force_cpu
from src.evaluation.band_labels import BAND_LABELS, label as band_label
from src.evaluation.features_v2 import load_features as load_bundle_features
from src.evaluation.risk_bands import HIGH, LOW, MEDIUM, bands as assign_bands
from src.evaluation.subgroups import age_groups

DEFAULT_DB = Path("data/credit.duckdb")
DEFAULT_BUNDLE = Path("artifacts/models/xgb-frozenv2-20261202-c0b4bb4")
DEFAULT_CONFIG = Path("configs/training.yaml")
DEFAULT_DISPLAY_NAMES = Path("configs/feature_display_names.yaml")
DEFAULT_ARTIFACTS_DIR = Path("artifacts/segments")
DEFAULT_REPORTS_DIR = Path("reports")
DEFAULT_TAG = "frozenv2"

CANDIDATE_KS: tuple[int, ...] = (4, 6, 8, 10)
FORBIDDEN_COLUMNS: frozenset[str] = frozenset(
    {"sk_id_curr", "target", "fold", "code_gender"}
)
AUDIT_COLUMNS: tuple[str, ...] = (
    "sk_id_curr",
    "target",
    "code_gender",
    "days_birth",
    "region_rating_client",
)

# Columns stored as negative day/month offsets prior to application in Home Credit.
NEGATIVE_TIME_COLUMNS: frozenset[str] = frozenset(
    {
        "days_birth",
        "days_employed",
        "days_registration",
        "days_id_publish",
        "days_last_phone_change",
    }
)


def _is_negative_offset_col(col: str) -> bool:
    if col in NEGATIVE_TIME_COLUMNS:
        return True
    if "months_balance" in col:
        return True
    if "days_credit" in col or "days_decision" in col:
        return True
    return False


class NullColumnFilter(BaseEstimator, TransformerMixin):
    """Drop non-numeric, forbidden, and high-missingness (> max_null_rate) columns on train."""

    def __init__(
        self,
        max_null_rate: float = 0.50,
        excluded_columns: Sequence[str] = ("code_gender", "target", "sk_id_curr", "fold"),
    ) -> None:
        self.max_null_rate = max_null_rate
        self.excluded_columns = tuple(excluded_columns)

    def fit(self, X: pd.DataFrame, y: Any = None) -> NullColumnFilter:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("NullColumnFilter expects a pandas DataFrame")
        forbidden = set(self.excluded_columns) | FORBIDDEN_COLUMNS
        kept: list[str] = []
        dropped_null: list[str] = []
        excluded_present: list[str] = []
        null_rates: dict[str, float] = {}

        for col in X.columns:
            c_low = str(col).lower()
            if c_low in forbidden or str(col) in forbidden:
                excluded_present.append(str(col))
                continue
            s = X[col]
            if not (pd.api.types.is_numeric_dtype(s.dtype) or pd.api.types.is_bool_dtype(s.dtype)):
                excluded_present.append(str(col))
                continue
            rate = float(s.isna().mean())
            null_rates[str(col)] = rate
            if rate > self.max_null_rate or rate >= 1.0:
                dropped_null.append(str(col))
            else:
                kept.append(str(col))

        if not kept:
            raise ValueError("No columns remained after NullColumnFilter")
        assert "code_gender" not in kept and "target" not in kept

        self.feature_names_in_ = np.array([str(c) for c in X.columns], dtype=object)
        self.kept_columns_ = kept
        self.dropped_null_columns_ = dropped_null
        self.excluded_present_ = excluded_present
        self.null_rates_ = null_rates
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("NullColumnFilter expects a pandas DataFrame")
        missing = [c for c in self.kept_columns_ if c not in X.columns]
        if missing:
            raise ValueError(f"Missing expected columns at transform time: {missing[:5]}")
        data = {
            col: pd.to_numeric(X[col], errors="coerce").to_numpy(dtype="float64", copy=False)
            for col in self.kept_columns_
        }
        return pd.DataFrame(data, index=X.index)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array(self.kept_columns_, dtype=object)


class SkewLog1pTransformer(BaseEstimator, TransformerMixin):
    """Apply log1p to columns that are non-negative and have skewness > skew_threshold on train."""

    def __init__(self, skew_threshold: float = 2.0) -> None:
        self.skew_threshold = skew_threshold

    def fit(self, X: pd.DataFrame, y: Any = None) -> SkewLog1pTransformer:
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        log_cols: list[str] = []
        skews: dict[str, float] = {}

        for col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce").dropna().astype("float64")
            if len(s) < 3 or s.nunique() < 2:
                continue
            if bool((s >= 0.0).all()):
                sk = float(s.skew())
                if np.isfinite(sk):
                    skews[str(col)] = sk
                    if sk > self.skew_threshold:
                        log_cols.append(str(col))

        self.feature_names_in_ = np.array([str(c) for c in df.columns], dtype=object)
        self.log_columns_ = log_cols
        self.skewness_ = skews
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cols = [str(c) for c in self.feature_names_in_]
        arr = (
            X[cols].to_numpy(dtype="float64", copy=True)
            if isinstance(X, pd.DataFrame)
            else np.asarray(X, dtype="float64").copy()
        )
        col_to_idx = {c: i for i, c in enumerate(cols)}
        for col in self.log_columns_:
            j = col_to_idx[col]
            col_arr = arr[:, j]
            mask = ~np.isnan(col_arr)
            col_arr[mask] = np.log1p(np.maximum(col_arr[mask], 0.0))
        idx = X.index if isinstance(X, pd.DataFrame) else None
        return pd.DataFrame(arr, index=idx, columns=cols)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array(self.feature_names_in_, dtype=object)


def build_segment_pipeline(
    k: int,
    seed: int = 42,
    n_init: int = 5,
    max_null_rate: float = 0.50,
    skew_threshold: float = 2.0,
) -> Pipeline:
    """Single sklearn Pipeline fitted strictly on train rows (no target, no code_gender)."""
    if n_init < 3:
        raise ValueError(f"n_init must be >= 3, got {n_init}")
    return Pipeline(
        [
            ("null_filter", NullColumnFilter(max_null_rate=max_null_rate)),
            ("skew_log1p", SkewLog1pTransformer(skew_threshold=skew_threshold)),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=k, random_state=seed, n_init=n_init)),
        ]
    )


def _read_db_meta(db_path: Path) -> dict[str, Any]:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        return {k: json.loads(v) for k, v in con.execute("SELECT key, value FROM meta").fetchall()}
    finally:
        con.close()


def select_candidate_columns(
    dtypes_train: dict[str, str],
    excluded_drift_prefixes: Sequence[str] = (),
) -> list[str]:
    """Deterministic numeric candidate columns from DuckDB metadata (excludes IDs, target, gender, drift)."""
    drift = tuple(excluded_drift_prefixes)
    cols: list[str] = []
    for col, dtype_str in dtypes_train.items():
        c = col.lower()
        if c in FORBIDDEN_COLUMNS:
            continue
        if drift and c.startswith(drift):
            continue
        dt_low = dtype_str.lower()
        if any(tok in dt_low for tok in ("int", "float", "double", "bool")):
            cols.append(col)
    assert "code_gender" not in cols and "target" not in cols and "sk_id_curr" not in cols
    return cols


def load_role_features_and_audit(
    db_path: Path,
    role: str,
    candidate_cols: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read-only DuckDB load of only needed columns for ``role`` ('train' or 'holdout')."""
    if role not in ("train", "holdout"):
        raise ValueError(f"role must be 'train' or 'holdout', got {role!r}")
    view = "v_train" if role == "train" else "v_holdout"
    meta_cols = list(AUDIT_COLUMNS) + (["fold"] if role == "train" else [])
    needed = list(dict.fromkeys([*meta_cols, *candidate_cols]))

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        quoted = ", ".join(f'"{c}"' for c in needed)
        df = con.execute(f"SELECT {quoted} FROM {view}").fetchdf()
    finally:
        con.close()

    df.columns = [c.lower() for c in df.columns]
    audit_df = df[[c.lower() for c in meta_cols]].copy()
    X = df[[c.lower() for c in candidate_cols]].copy()
    assert "code_gender" not in X.columns and "target" not in X.columns
    return X, audit_df


def evaluate_k_candidates(
    X_train: pd.DataFrame,
    ks: Sequence[int] = CANDIDATE_KS,
    seed: int = 42,
    n_init: int = 5,
    sample_size: int = 20_000,
    max_null_rate: float = 0.50,
    skew_threshold: float = 2.0,
) -> tuple[int, Pipeline, list[dict[str, Any]], str]:
    """Fit KMeans pipelines on train only and choose k by 20k silhouette + business readability."""
    if "target" in X_train.columns or "code_gender" in X_train.columns:
        raise ValueError("Forbidden column present in X_train")

    n_rows = len(X_train)
    rng = np.random.default_rng(seed)
    n_samp = min(sample_size, n_rows)
    sample_idx = np.sort(rng.choice(n_rows, size=n_samp, replace=False))

    results: list[dict[str, Any]] = []
    pipelines: dict[int, Pipeline] = {}

    for k in ks:
        pipe = build_segment_pipeline(
            k=k,
            seed=seed,
            n_init=n_init,
            max_null_rate=max_null_rate,
            skew_threshold=skew_threshold,
        )
        pipe.fit(X_train)
        Z_sample = pipe[:-1].transform(X_train.iloc[sample_idx])
        labels_all = np.asarray(pipe.named_steps["kmeans"].labels_, dtype=int)
        labels_sample = labels_all[sample_idx]
        n_unique_sample = len(np.unique(labels_sample))
        sil = (
            float(silhouette_score(Z_sample, labels_sample))
            if 1 < n_unique_sample < len(labels_sample)
            else -1.0
        )
        counts = np.bincount(labels_all, minlength=k)
        shares = counts / float(n_rows)
        n_substantial = int((shares >= 0.02).sum())
        n_splinter = int((shares < 0.01).sum())

        results.append(
            {
                "k": int(k),
                "silhouette_20k": round(sil, 6),
                "inertia": float(pipe.named_steps["kmeans"].inertia_),
                "min_share": round(float(shares.min()), 6),
                "max_share": round(float(shares.max()), 6),
                "n_substantial_ge_2pct": n_substantial,
                "n_splinter_lt_1pct": n_splinter,
                "cluster_shares_sorted": [round(float(s), 5) for s in sorted(shares, reverse=True)],
            }
        )
        pipelines[int(k)] = pipe

    chosen_k, reason = _choose_readable_k(results)
    return chosen_k, pipelines[chosen_k], results, reason


def _choose_readable_k(candidates: list[dict[str, Any]]) -> tuple[int, str]:
    """Deterministic k selection balancing 20k silhouette and portfolio interpretability."""
    best_sil_row = max(candidates, key=lambda r: r["silhouette_20k"])

    # Readable candidates: >= 4 substantial segments (>=2% share each), largest segment <= 60%,
    # and manageable table cardinality (k <= 8 preferred for business reporting).
    readable = [
        r
        for r in candidates
        if r["n_substantial_ge_2pct"] >= 4 and r["max_share"] <= 0.60 and r["k"] <= 8
    ]
    if not readable:
        readable = [r for r in candidates if r["n_substantial_ge_2pct"] >= 3 and r["k"] <= 8] or list(candidates)

    chosen = max(readable, key=lambda r: (r["silhouette_20k"], -r["n_splinter_lt_1pct"], -r["k"]))

    # If the chosen candidate still lumps >45% of applicants into one bucket and the next larger
    # readable k (<=8) splits it while staying within 0.025 silhouette without extra splinter clusters,
    # prefer the finer readable split; otherwise keep the silhouette winner among readable candidates.
    for alt in sorted(readable, key=lambda r: r["k"]):
        if (
            alt["k"] > chosen["k"]
            and chosen["max_share"] > 0.45
            and alt["max_share"] < chosen["max_share"] - 0.05
            and alt["n_substantial_ge_2pct"] > chosen["n_substantial_ge_2pct"]
            and (chosen["silhouette_20k"] - alt["silhouette_20k"]) <= 0.025
            and alt["n_splinter_lt_1pct"] <= chosen["n_splinter_lt_1pct"] + 1
        ):
            chosen = alt
            break

    if chosen["k"] == best_sil_row["k"]:
        reason = (
            f"k={chosen['k']} achieved the highest 20k-sample silhouette ({chosen['silhouette_20k']:.4f}) "
            f"among {tuple(r['k'] for r in candidates)} while maintaining {chosen['n_substantial_ge_2pct']} "
            f"substantial borrower segments (>=2% portfolio share each, max segment share {chosen['max_share']:.1%}) "
            f"for concise business readability."
        )
    else:
        reason = (
            f"Raw 20k silhouette peaked at k={best_sil_row['k']} ({best_sil_row['silhouette_20k']:.4f}, "
            f"with {best_sil_row['n_substantial_ge_2pct']} segments >=2% share and max share {best_sil_row['max_share']:.1%}), "
            f"whereas k={chosen['k']} (silhouette {chosen['silhouette_20k']:.4f}) provided "
            f"{chosen['n_substantial_ge_2pct']} substantial segments (max share {chosen['max_share']:.1%}) "
            f"with clear business separation and without splintering into {max(r['k'] for r in candidates)}-way micro-buckets."
        )
    return int(chosen["k"]), reason


def compare_cluster_vs_supervised_fold0(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    fold_train: np.ndarray,
    ids_train: np.ndarray,
    oof_df: pd.DataFrame | None,
    chosen_k: int,
    seed: int = 42,
    n_init: int = 5,
    max_null_rate: float = 0.50,
    skew_threshold: float = 2.0,
) -> list[dict[str, Any]]:
    """Honest validation comparison on fold 0 (fit strictly on folds != 0; never holdout)."""
    val_mask = np.asarray(fold_train == 0, dtype=bool)
    tr_mask = ~val_mask
    if not val_mask.any() or not tr_mask.any():
        raise ValueError("fold_train must contain both fold == 0 and fold != 0 rows")

    X_tr = X_train.iloc[tr_mask].reset_index(drop=True)
    y_tr = np.asarray(y_train[tr_mask], dtype=int)
    X_val = X_train.iloc[val_mask].reset_index(drop=True)
    y_val = np.asarray(y_train[val_mask], dtype=int)
    ids_val = np.asarray(ids_train[val_mask], dtype=int)
    base_rate_tr = float(y_tr.mean())

    ks_to_run = list(dict.fromkeys([2, int(chosen_k), 20]))
    rows: list[dict[str, Any]] = []

    for k in ks_to_run:
        if k >= len(X_tr):
            continue
        pipe = build_segment_pipeline(
            k=k,
            seed=seed,
            n_init=n_init,
            max_null_rate=max_null_rate,
            skew_threshold=skew_threshold,
        )
        pipe.fit(X_tr)
        c_tr = pipe.predict(X_tr)
        c_val = pipe.predict(X_val)

        cluster_rates = np.full(k, base_rate_tr, dtype="float64")
        for cid in range(k):
            m = c_tr == cid
            if m.any():
                cluster_rates[cid] = float(y_tr[m].mean())

        p_cluster = cluster_rates[c_val]
        binary_risky = (p_cluster > base_rate_tr).astype("float64")

        rows.append(
            {
                "method": f"Cluster-only KMeans (k={k}, train-fold empirical rate)",
                "k": int(k),
                "n_val": int(len(y_val)),
                "roc_auc": round(float(roc_auc_score(y_val, p_cluster)), 4),
                "roc_auc_binary_risky_unrisky": round(float(roc_auc_score(y_val, binary_risky)), 4),
                "pr_auc": round(float(average_precision_score(y_val, p_cluster)), 4),
                "reference_roc_auc": 0.504 if k == 2 else (0.618 if k == 20 else None),
            }
        )

    if oof_df is not None:
        oof_f0 = oof_df.loc[oof_df["fold"] == 0, ["sk_id_curr", "p_raw", "target"]].copy()
        aligned = pd.DataFrame({"sk_id_curr": ids_val, "y_check": y_val}).merge(
            oof_f0, on="sk_id_curr", how="inner", validate="1:1"
        )
        assert len(aligned) == len(y_val), "Fold-0 OOF rows did not match v_train fold==0 IDs"
        assert np.array_equal(aligned["y_check"].to_numpy(dtype=int), aligned["target"].to_numpy(dtype=int))
        p_sup = aligned["p_raw"].to_numpy(dtype="float64")
        rows.append(
            {
                "method": "Supervised production model (XGBoost OOF on fold 0)",
                "k": None,
                "n_val": int(len(y_val)),
                "roc_auc": round(float(roc_auc_score(y_val, p_sup)), 4),
                "roc_auc_binary_risky_unrisky": None,
                "pr_auc": round(float(average_precision_score(y_val, p_sup)), 4),
                "reference_roc_auc": 0.795,
            }
        )

    return rows


def humanize_feature_difference(
    col: str,
    smd: float,
    seg_median: float | None,
    pop_median: float | None,
    display_names: dict[str, str],
) -> dict[str, Any]:
    """Translate a standardized mean difference into plain business language."""
    base_name = display_names.get(col, col.replace("_", " "))
    if col == "days_birth":
        seg_val = round(-seg_median / 365.25, 1) if seg_median is not None and np.isfinite(seg_median) else None
        pop_val = round(-pop_median / 365.25, 1) if pop_median is not None and np.isfinite(pop_median) else None
        direction = "Younger applicants" if smd > 0 else "Older applicants"
        detail = f"median {seg_val} vs {pop_val} yrs" if seg_val is not None and pop_val is not None else "age profile"
        text = f"{direction} ({detail}, SMD {smd:+.2f})"
    elif col == "days_employed":
        seg_val = round(-seg_median / 365.25, 1) if seg_median is not None and np.isfinite(seg_median) else None
        pop_val = round(-pop_median / 365.25, 1) if pop_median is not None and np.isfinite(pop_median) else None
        direction = "Shorter current job tenure" if smd > 0 else "Longer current job tenure"
        detail = f"median {seg_val} vs {pop_val} yrs" if seg_val is not None and pop_val is not None else "employment tenure"
        text = f"{direction} ({detail}, SMD {smd:+.2f})"
    elif col == "days_employed_is_anomalous":
        direction = "Mostly pensioners / non-employed sentinel records" if smd > 0 else "Active salaried / employed records"
        text = f"{direction} ({base_name}, SMD {smd:+.2f})"
    elif col.endswith("_has_history"):
        source = base_name.replace(": has history", "").strip()
        direction = f"More likely to have {source.lower()} records" if smd > 0 else f"Little or no {source.lower()} history"
        text = f"{direction} (SMD {smd:+.2f})"
    elif _is_negative_offset_col(col):
        clean = (
            base_name.replace("(days before application)", "")
            .replace("(days ago)", "")
            .replace("(relative to application)", "")
            .replace("(days)", "")
            .strip()
        )
        direction = f"More recent {clean.lower()}" if smd > 0 else f"Longer-standing {clean.lower()}"
        text = f"{direction} (SMD {smd:+.2f})"
    else:
        direction = "Higher" if smd > 0 else "Lower"
        if seg_median is not None and pop_median is not None and np.isfinite(seg_median) and np.isfinite(pop_median):
            text = f"{direction} {base_name.lower()} (median {seg_median:,.2f} vs {pop_median:,.2f}, SMD {smd:+.2f})"
        else:
            text = f"{direction} {base_name.lower()} (SMD {smd:+.2f})"

    return {
        "feature": col,
        "display_name": base_name,
        "smd": round(float(smd), 3),
        "segment_median": None if seg_median is None or not np.isfinite(seg_median) else round(float(seg_median), 4),
        "population_median": None if pop_median is None or not np.isfinite(pop_median) else round(float(pop_median), 4),
        "description": text,
    }


def build_segment_persona(top_features: list[dict[str, Any]], age_mix: dict[str, float], seg_rank: int) -> str:
    """Create a concise plain-business persona headline from top distinguishing features."""
    phrases: list[str] = []
    seen_themes: set[str] = set()

    for item in top_features:
        f = item["feature"]
        smd = float(item["smd"])
        if ("pos_" in f and "dpd" in f) and "pos_dpd" not in seen_themes:
            phrases.append("POS past-due history" if smd > 0 else "on-time POS history")
            seen_themes.add("pos_dpd")
        elif (("inst_" in f or "installments_" in f) and ("late" in f or "unpaid" in f or "underpaid" in f)) and "inst_delinq" not in seen_themes:
            phrases.append("late or underpaid instalments" if smd > 0 else "timely instalment payments")
            seen_themes.add("inst_delinq")
        elif ("bureau" in f and "overdue" in f) and "bur_delinq" not in seen_themes:
            phrases.append("external bureau arrears" if smd > 0 else "no bureau arrears")
            seen_themes.add("bur_delinq")
        elif ("credit_card" in f or f.startswith("w_cc_") or "cc_" in f) and "cc" not in seen_themes:
            phrases.append("active credit-card usage" if smd > 0 else "no credit-card history")
            seen_themes.add("cc")
        elif f == "days_employed_is_anomalous" and smd > 0.5 and "age_emp" not in seen_themes:
            phrases.append("older / pensioner profile")
            seen_themes.add("age_emp")
        elif f == "days_birth" and "age_emp" not in seen_themes:
            phrases.append("younger applicants" if smd > 0 else "older applicants")
            seen_themes.add("age_emp")
        elif f in ("previous_application_has_history", "pos_cash_balance_has_history", "installments_payments_has_history") and smd < -0.5 and "prev" not in seen_themes:
            phrases.append("first-time / no prior internal loans")
            seen_themes.add("prev")
        elif "refused" in f and smd > 0 and "refused" not in seen_themes:
            phrases.append("prior refused applications")
            seen_themes.add("refused")
        elif ("previous_application" in f or f.startswith("prevst_") or "pos_" in f or "inst_" in f) and "prev" not in seen_themes:
            phrases.append("repeat POS & instalment borrowers" if smd > 0 else "light internal loan history")
            seen_themes.add("prev")
        elif f == "bureau_has_history" and smd < -0.5 and "bureau" not in seen_themes:
            phrases.append("no external bureau record")
            seen_themes.add("bureau")
        elif ("bureauac_active" in f or "bureau_active" in f) and "bureau_act" not in seen_themes:
            phrases.append("active external bureau credit" if smd > 0 else "few active bureau lines")
            seen_themes.add("bureau_act")
        elif ("bureauac_closed" in f or "bureau_closed" in f or "bureau" in f) and "bureau" not in seen_themes:
            phrases.append("extensive external bureau history" if smd > 0 else "thin external bureau file")
            seen_themes.add("bureau")
        elif f.startswith("ext_source") and "ext" not in seen_themes:
            phrases.append("high external credit scores" if smd > 0 else "low external credit scores")
            seen_themes.add("ext")
        elif ("amt_credit" in f or "amt_income" in f or "amt_goods" in f) and "amt" not in seen_themes:
            phrases.append("larger-ticket / higher-income loans" if smd > 0 else "smaller-ticket loans")
            seen_themes.add("amt")

        if len(phrases) >= 3:
            break

    if not phrases:
        if age_mix.get("60+", 0.0) > 0.35:
            phrases.append("mature borrowers")
        elif age_mix.get("<30", 0.0) > 0.30:
            phrases.append("younger borrowers")
        else:
            phrases.append("mainstream retail borrowers")
        if top_features:
            phrases.append(top_features[0]["display_name"].lower())

    headline = ", ".join(phrases[:3])
    return f"Segment S{seg_rank}: {headline[0].upper() + headline[1:]}"


def describe_segments_and_audit(
    pipeline: Pipeline,
    X_eval: pd.DataFrame,
    audit_df: pd.DataFrame,
    p_cal: np.ndarray,
    low_max: float,
    medium_max: float,
    display_names: dict[str, str],
    proxy_ratio_threshold: float = 2.0,
) -> dict[str, Any]:
    """Predict-only segment description and proxy-bias audit (never refits pipeline)."""
    if len(X_eval) != len(audit_df) or len(X_eval) != len(p_cal):
        raise ValueError("Row count mismatch between X_eval, audit_df, and p_cal")

    raw_clusters = np.asarray(pipeline.predict(X_eval), dtype=int)
    Z_eval = np.asarray(pipeline[:-1].transform(X_eval), dtype="float64")
    kept_cols = list(pipeline.named_steps["null_filter"].kept_columns_)
    X_kept = X_eval[kept_cols]

    pop_mean = Z_eval.mean(axis=0)
    pop_std = np.where(Z_eval.std(axis=0) > 1e-12, Z_eval.std(axis=0), 1.0)
    pop_medians = X_kept.median(axis=0, skipna=True).to_dict()

    y = audit_df["target"].to_numpy(dtype="float64")
    p_arr = np.asarray(p_cal, dtype="float64")
    band_vals = np.asarray(assign_bands(p_arr, low_max, medium_max), dtype=object)

    work = audit_df.copy().reset_index(drop=True)
    work["raw_cluster"] = raw_clusters
    work["p_cal"] = p_arr
    work["risk_band"] = band_vals
    work["age_group"] = age_groups(work["days_birth"]).fillna("unknown").astype(str)
    work["region_group"] = (
        work["region_rating_client"]
        .map(lambda v: f"Region {int(v)}" if pd.notna(v) else "unknown")
        .astype(str)
    )
    work["gender_audit"] = work["code_gender"].fillna("unknown").astype(str)

    k = int(pipeline.named_steps["kmeans"].n_clusters)
    # Order segments deterministically by mean calibrated PD ascending (lowest to highest risk).
    cluster_order = sorted(
        range(k),
        key=lambda cid: (
            float(p_arr[raw_clusters == cid].mean()) if (raw_clusters == cid).any() else float("inf"),
            cid,
        ),
    )

    n_total = len(work)
    pop_shares: dict[str, dict[str, float]] = {}
    for attr_col, attr_key in (
        ("age_group", "age_group"),
        ("region_group", "region_rating_client"),
        ("gender_audit", "code_gender"),
    ):
        vc = work[attr_col].value_counts(dropna=False)
        pop_shares[attr_key] = {str(grp): float(cnt / n_total) for grp, cnt in vc.sort_index().items()}

    segments: list[dict[str, Any]] = []
    proxy_flags: list[dict[str, Any]] = []
    substantive_ratios: list[dict[str, Any]] = []

    for rank_idx, cid in enumerate(cluster_order, start=1):
        mask = raw_clusters == cid
        n_seg = int(mask.sum())
        if n_seg == 0:
            continue

        seg_z_mean = Z_eval[mask].mean(axis=0)
        smds = (seg_z_mean - pop_mean) / pop_std
        top_idx = np.argsort(-np.abs(smds), kind="stable")[:5]
        seg_medians = X_kept.iloc[mask].median(axis=0, skipna=True).to_dict()

        top_features = [
            humanize_feature_difference(
                col=kept_cols[j],
                smd=float(smds[j]),
                seg_median=seg_medians.get(kept_cols[j]),
                pop_median=pop_medians.get(kept_cols[j]),
                display_names=display_names,
            )
            for j in top_idx
        ]

        sub = work.loc[mask]
        age_mix = {
            grp: round(float((sub["age_group"] == grp).mean()), 4)
            for grp in ("<30", "30-39", "40-49", "50-59", "60+")
            if grp in pop_shares["age_group"] or (sub["age_group"] == grp).any()
        }
        region_mix = {
            grp: round(float((sub["region_group"] == grp).mean()), 4)
            for grp in sorted(pop_shares["region_rating_client"])
        }
        gender_mix = {
            grp: round(float((sub["gender_audit"] == grp).mean()), 4)
            for grp in sorted(pop_shares["code_gender"])
        }

        persona = build_segment_persona(top_features, age_mix, rank_idx)

        band_shares = {
            b: round(float((sub["risk_band"] == b).mean()), 4)
            for b in (LOW, MEDIUM, HIGH)
        }
        band_label_shares = {band_label(b): sh for b, sh in band_shares.items()}

        for attr_key, mix_dict in (
            ("age_group", age_mix),
            ("region_rating_client", region_mix),
            ("code_gender", gender_mix),
        ):
            for grp, seg_sh in mix_dict.items():
                if grp == "unknown":
                    continue
                pop_sh = pop_shares[attr_key].get(grp, 0.0)
                if pop_sh >= 0.005:
                    ratio = seg_sh / pop_sh
                    entry = {
                        "segment_id": f"S{rank_idx}",
                        "persona": persona,
                        "attribute": attr_key,
                        "group": grp,
                        "segment_share": round(float(seg_sh), 4),
                        "population_share": round(float(pop_sh), 4),
                        "ratio_vs_population": round(float(ratio), 2),
                    }
                    substantive_ratios.append(entry)
                    if ratio > proxy_ratio_threshold:
                        proxy_flags.append(entry)

        segments.append(
            {
                "segment_id": f"S{rank_idx}",
                "kmeans_cluster_index": int(cid),
                "persona": persona,
                "n": n_seg,
                "share": round(float(n_seg / n_total), 4),
                "default_rate": round(float(y[mask].mean()), 4),
                "mean_calibrated_pd": round(float(p_arr[mask].mean()), 4),
                "calib_gap": round(float(p_arr[mask].mean() - y[mask].mean()), 4),
                "band_shares": band_shares,
                "band_label_shares": band_label_shares,
                "top_features": top_features,
                "age_mix": age_mix,
                "region_mix": region_mix,
                "gender_mix_audit_only": gender_mix,
            }
        )

    top_ratios = sorted(
        substantive_ratios, key=lambda r: (-r["ratio_vs_population"], r["segment_id"], r["attribute"], r["group"])
    )[:5]

    return {
        "n_rows": n_total,
        "base_default_rate": round(float(y.mean()), 4),
        "mean_calibrated_pd": round(float(p_arr.mean()), 4),
        "population_band_shares": {
            b: round(float((band_vals == b).mean()), 4) for b in (LOW, MEDIUM, HIGH)
        },
        "population_shares": {
            k_attr: {g: round(v, 4) for g, v in mp.items()}
            for k_attr, mp in pop_shares.items()
        },
        "segments": segments,
        "proxy_dominance_flags": proxy_flags,
        "top_substantive_ratios": top_ratios,
        "proxy_ratio_threshold": proxy_ratio_threshold,
    }


def _git_sha_short() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, timeout=5)
        return out.strip()
    except Exception:
        return "unknown"


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    head = "| " + " | ".join(headers) + " |"
    sep = "|" + "|".join("---" for _ in headers) + "|"
    body = ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]
    return "\n".join([head, sep, *body])


def render_segments_markdown(payload: dict[str, Any]) -> str:
    """Render deterministic Markdown report matching reports/ project conventions."""
    meta = payload["metadata"]
    holdout = payload["holdout_summary"]
    low_lbl = band_label(LOW)
    med_lbl = band_label(MEDIUM)
    high_lbl = band_label(HIGH)

    lines: list[str] = [
        f"# Portfolio segments report — `{meta['tag']}`",
        "",
        f"Data version: `{meta['data_version']}` (`{meta['db_path']}`, read-only) · "
        f"Production bundle: `{meta['bundle_version']}` (CPU inference only) · "
        f"Seed: `{meta['seed']}` · Chosen `k = {meta['chosen_k']}` "
        f"(20k train silhouette `{meta['chosen_silhouette_20k']:.4f}`) · "
        f"Commit: `{meta['git_sha']}`",
        "",
        "> **Governance & decision-support notice:** **segments describe; the calibrated PD decides.** "
        "Unsupervised clusters never enter model features, risk thresholds, or lending decisions. "
        f"Display labels (`{LOW}` → **{low_lbl}**, `{MEDIUM}` → **{med_lbl}**, `{HIGH}` → **{high_lbl}**) "
        f"are decision-support indicators only, never automatic approval or rejection (`{med_lbl}` prompts "
        "human review by a credit specialist and is never a rejection).",
        "",
        "## 1. Protocol & holdout discipline",
        "",
        f"- **Leakage prevention:** All preprocessing steps (`NullColumnFilter` > {meta['max_null_rate']:.0%} null, "
        f"`SkewLog1pTransformer` skew > {meta['skew_threshold']}, median `SimpleImputer`, `StandardScaler`) and `KMeans` "
        f"were fitted strictly on `role='train'` (`v_train`, `n = {meta['n_train']:,}`). `target`, `sk_id_curr`, `fold`, "
        "`code_gender`, string columns, and drift-excluded prefixes were excluded from clustering inputs; "
        "`*_has_history` flags (`" + "`, `".join(meta["kept_has_history_columns"]) + "`) were retained as signal.",
        "- **Holdout discipline:** `role='holdout'` (`v_holdout`, "
        f"`n = {holdout['n_rows']:,}`) had **zero influence** on `k`, feature filtering, log1p selection, imputation, "
        "scaling, or risk thresholds (`low_max = "
        f"{meta['low_max']:.6f}`, `medium_max = {meta['medium_max']:.6f}`). Holdout rows were scored once in "
        "predict-only mode with the frozen `artifacts/segments/"
        f"{meta['tag']}/pipeline.joblib` pipeline and frozen CPU supervised bundle. `application_test` was not used.",
        f"- **Kept numeric features:** `{meta['n_kept_features']}` kept out of `{meta['n_candidate_features']}` "
        f"numeric candidates (`{meta['n_dropped_null_features']}` dropped for >50% train missingness; "
        f"`{meta['n_log1p_features']}` skewed non-negative columns log1p-transformed).",
        "",
        "## 2. Selecting `k` on train (20k fixed sample + business readability)",
        "",
    ]

    k_rows = [
        [
            r["k"],
            f"{r['silhouette_20k']:.4f}",
            f"{r['inertia']:,.0f}",
            f"{r['min_share']:.2%}",
            f"{r['max_share']:.2%}",
            r["n_substantial_ge_2pct"],
            r["n_splinter_lt_1pct"],
        ]
        for r in payload["k_selection"]["candidates"]
    ]
    lines.append(
        _md_table(
            ["k", "Silhouette (20k train)", "Train inertia", "Min share", "Max share", "Segments >= 2%", "Splinters < 1%"],
            k_rows,
        )
    )
    lines.extend(
        [
            "",
            f"**Selection rationale:** {payload['k_selection']['reason']}",
            "",
            "## 3. Holdout portfolio overview by segment (`v_holdout`, predict-only)",
            "",
            f"Overall holdout (`n = {holdout['n_rows']:,}`): observed default rate **{holdout['base_default_rate']:.2%}**, "
            f"mean calibrated PD **{holdout['mean_calibrated_pd']:.2%}**, band mix "
            f"**{low_lbl}** (`{LOW}`) {holdout['population_band_shares'][LOW]:.1%} · "
            f"**{med_lbl}** (`{MEDIUM}`) {holdout['population_band_shares'][MEDIUM]:.1%} · "
            f"**{high_lbl}** (`{HIGH}`) {holdout['population_band_shares'][HIGH]:.1%}.",
            "",
        ]
    )

    seg_rows = [
        [
            s["persona"],
            f"{s['n']:,}",
            f"{s['share']:.2%}",
            f"{s['default_rate']:.2%}",
            f"{s['mean_calibrated_pd']:.2%}",
            f"{s['band_shares'][LOW]:.1%}",
            f"{s['band_shares'][MEDIUM]:.1%}",
            f"{s['band_shares'][HIGH]:.1%}",
        ]
        for s in holdout["segments"]
    ]
    lines.append(
        _md_table(
            [
                "Segment (business profile)",
                "Holdout n",
                "Portfolio share",
                "Default rate",
                "Mean cal. PD",
                f"{low_lbl} ({LOW})",
                f"{med_lbl} ({MEDIUM})",
                f"{high_lbl} ({HIGH})",
            ],
            seg_rows,
        )
    )

    lines.extend(["", "## 4. Distinguishing borrower characteristics per segment", ""])
    for s in holdout["segments"]:
        lines.append(
            f"### {s['persona']} (`n = {s['n']:,}`, {s['share']:.2%} of holdout · "
            f"default {s['default_rate']:.2%} · mean PD {s['mean_calibrated_pd']:.2%})"
        )
        lines.append("")
        lines.append(
            f"- **Calibrated PD band shares** (decision support, not automatic approve/reject): "
            f"**{low_lbl}** (`{LOW}`) {s['band_shares'][LOW]:.1%}, "
            f"**{med_lbl}** (`{MEDIUM}`) {s['band_shares'][MEDIUM]:.1%}, "
            f"**{high_lbl}** (`{HIGH}`) {s['band_shares'][HIGH]:.1%}."
        )
        lines.append("- **Top 5 distinguishing features** (standardized mean difference vs holdout population):")
        for tf in s["top_features"]:
            lines.append(f"  1. {tf['description']} — `{tf['feature']}`")
        lines.append("")

    lines.extend(
        [
            "## 5. Cluster-only vs supervised model comparison (validation fold 0)",
            "",
            "Measured strictly on `v_train` validation `fold = 0` (`n = "
            f"{payload['fold0_comparison'][0]['n_val']:,}`; cluster models fitted on `fold != 0` only, "
            "supervised score taken from out-of-fold predictions trained on `fold != 0`; holdout never used):",
            "",
        ]
    )
    cmp_rows = [
        [
            r["method"],
            r["n_val"],
            f"{r['roc_auc']:.4f}",
            "—" if r["roc_auc_binary_risky_unrisky"] is None else f"{r['roc_auc_binary_risky_unrisky']:.4f}",
            f"{r['pr_auc']:.4f}",
            "—" if r["reference_roc_auc"] is None else f"{r['reference_roc_auc']:.3f}",
        ]
        for r in payload["fold0_comparison"]
    ]
    lines.append(
        _md_table(
            [
                "Scoring approach (fold 0)",
                "Validation n",
                "ROC-AUC",
                "Binary risky/unrisky ROC-AUC",
                "PR-AUC",
                "Prior reference AUC",
            ],
            cmp_rows,
        )
    )
    lines.extend(
        [
            "",
            "**Conclusion:** Unsupervised KMeans captures coarse socio-demographic and credit-utilization groupings "
            "but leaves substantial default risk unseparated compared with the calibrated 354-feature XGBoost model. "
            "Therefore, **segments describe; the calibrated PD decides**.",
            "",
            "## 6. Demographic & proxy-bias audit (statistical audit only, not proof of fairness)",
            "",
            "`code_gender` is excluded from both clustering and the supervised model (`decisions/0002`). "
            "Age (`days_birth` / `ft_age_years`) and region (`region_rating_client`) remain correlated with credit "
            "history length and observed default rates; the supervised model's holdout age High-band gap "
            "(`14.1 -> 15.0 pp`: `<30` High 17.8% vs `60+` High 2.8%) remains an open governance item requiring "
            "business and legal review.",
            "",
            "### 6.1 Age-group mix by segment (vs holdout population)",
            "",
        ]
    )

    age_cols = ["<30", "30-39", "40-49", "50-59", "60+"]
    age_rows: list[list[str]] = [
        [
            "Holdout population",
            *[f"{holdout['population_shares']['age_group'].get(g, 0.0):.1%}" for g in age_cols],
        ]
    ]
    for s in holdout["segments"]:
        age_rows.append([s["persona"], *[f"{s['age_mix'].get(g, 0.0):.1%}" for g in age_cols]])
    lines.append(_md_table(["Group / Segment", *age_cols], age_rows))

    lines.extend(["", "### 6.2 Region rating & gender (audit-only) mix by segment", ""])
    reg_cols = sorted(holdout["population_shares"]["region_rating_client"])
    gen_cols = [g for g in ("F", "M") if g in holdout["population_shares"]["code_gender"]]
    rg_rows: list[list[str]] = [
        [
            "Holdout population",
            *[f"{holdout['population_shares']['region_rating_client'].get(g, 0.0):.1%}" for g in reg_cols],
            *[f"{holdout['population_shares']['code_gender'].get(g, 0.0):.1%}" for g in gen_cols],
        ]
    ]
    for s in holdout["segments"]:
        rg_rows.append(
            [
                s["persona"],
                *[f"{s['region_mix'].get(g, 0.0):.1%}" for g in reg_cols],
                *[f"{s['gender_mix_audit_only'].get(g, 0.0):.1%}" for g in gen_cols],
            ]
        )
    lines.append(
        _md_table(
            ["Group / Segment", *reg_cols, *[f"Gender {g} (audit)" for g in gen_cols]],
            rg_rows,
        )
    )

    lines.extend(["", "### 6.3 Proxy dominance flags (`segment share > 2.0x population share`)", ""])
    flags = holdout["proxy_dominance_flags"]
    if flags:
        flag_rows = [
            [
                fl["persona"],
                fl["attribute"],
                fl["group"],
                f"{fl['segment_share']:.1%}",
                f"{fl['population_share']:.1%}",
                f"{fl['ratio_vs_population']:.2f}x",
            ]
            for fl in flags
        ]
        lines.append(
            _md_table(
                ["Segment", "Audit attribute", "Subgroup", "Segment share", "Population share", "Ratio vs pop."],
                flag_rows,
            )
        )
        lines.append("")
        lines.append(
            f"Plain audit finding: `{len(flags)}` segment-subgroup cell(s) exceed `2.0x` population representation "
            "(for example, pensioner / non-employed or young thin-file segments concentrating specific age brackets). "
            "Do not use segment membership for credit eligibility, pricing, or automated decisions; fairness is not claimed."
        )
    else:
        top_r = holdout.get("top_substantive_ratios") or []
        peak_note = ""
        if top_r:
            best = top_r[0]
            peak_note = (
                f" Peak observed over-representation is `{best['ratio_vs_population']:.2f}x` "
                f"(`{best['attribute']} = {best['group']}` at {best['segment_share']:.1%} in `{best['segment_id']}` "
                f"vs {best['population_share']:.1%} in the holdout population)."
            )
        lines.append(
            "Plain audit finding: No substantive demographic subgroup (`pop_share >= 0.5%`, excluding missing/unknown) "
            "exceeded `2.0x` of its holdout population share across `age_group`, `region_rating_client`, or "
            f"`code_gender`.{peak_note} Moderate demographic skew across segments still exists (see tables above), "
            "and statistical parity or fairness is not claimed."
        )

    lines.append("")
    return "\n".join(lines)


def run_segmentation(
    tag: str = DEFAULT_TAG,
    db_path: Path = DEFAULT_DB,
    bundle_path: Path = DEFAULT_BUNDLE,
    config_path: Path = DEFAULT_CONFIG,
    display_names_path: Path = DEFAULT_DISPLAY_NAMES,
    artifacts_root: Path = DEFAULT_ARTIFACTS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    ks: Sequence[int] = CANDIDATE_KS,
    seed: int = 42,
    n_init: int = 5,
    sample_size: int = 20_000,
    max_null_rate: float = 0.50,
    skew_threshold: float = 2.0,
) -> dict[str, Any]:
    """End-to-end train-only segmentation fit, fold-0 validation comparison, and holdout description."""
    db_path = Path(db_path)
    bundle_path = Path(bundle_path)
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    display_names = (
        yaml.safe_load(Path(display_names_path).read_text(encoding="utf-8"))
        if Path(display_names_path).exists()
        else {}
    ) or {}

    db_meta = _read_db_meta(db_path)
    candidate_cols = select_candidate_columns(
        db_meta["dtypes_train"],
        excluded_drift_prefixes=cfg.get("excluded_drift_prefixes") or (),
    )

    # 1. Load TRAIN rows only for fitting and validation fold-0 comparison.
    X_train, audit_train = load_role_features_and_audit(db_path, "train", candidate_cols)
    y_train = audit_train["target"].to_numpy(dtype=int)
    fold_train = audit_train["fold"].to_numpy(dtype=int)
    ids_train = audit_train["sk_id_curr"].to_numpy(dtype=int)

    # 2. Fit KMeans candidates on train only; pick k by 20k silhouette + readability.
    chosen_k, chosen_pipe, k_candidates, k_reason = evaluate_k_candidates(
        X_train=X_train,
        ks=ks,
        seed=seed,
        n_init=n_init,
        sample_size=sample_size,
        max_null_rate=max_null_rate,
        skew_threshold=skew_threshold,
    )

    # 3. Save versioned pipeline + config under artifacts/segments/<tag>/ (git-ignored).
    art_dir = Path(artifacts_root) / tag
    art_dir.mkdir(parents=True, exist_ok=True)
    pipe_path = art_dir / "pipeline.joblib"
    joblib.dump(chosen_pipe, pipe_path)

    nf: NullColumnFilter = chosen_pipe.named_steps["null_filter"]
    sl: SkewLog1pTransformer = chosen_pipe.named_steps["skew_log1p"]
    kept_history = [c for c in nf.kept_columns_ if c.endswith("_has_history")]

    bundle_meta = json.loads((bundle_path / "metadata.json").read_text(encoding="utf-8"))
    risk_policy = json.loads((bundle_path / "risk_policy.json").read_text(encoding="utf-8"))
    low_max = float(risk_policy["low_max"])
    medium_max = float(risk_policy["medium_max"])
    git_sha = _git_sha_short()

    seg_config = {
        "tag": tag,
        "seed": seed,
        "n_init": n_init,
        "chosen_k": chosen_k,
        "candidate_ks": list(ks),
        "sample_size": sample_size,
        "max_null_rate": max_null_rate,
        "skew_threshold": skew_threshold,
        "data_version": db_meta["data_version"],
        "bundle_version": bundle_meta["model_version"],
        "git_sha": git_sha,
        "n_train": int(len(X_train)),
        "candidate_columns": candidate_cols,
        "kept_columns": nf.kept_columns_,
        "dropped_null_columns": nf.dropped_null_columns_,
        "log1p_columns": sl.log_columns_,
        "kept_has_history_columns": kept_history,
        "k_selection": {"candidates": k_candidates, "reason": k_reason},
    }
    (art_dir / "config.json").write_text(json.dumps(seg_config, indent=2), encoding="utf-8")

    # 4. Honest cluster-only vs supervised comparison on validation fold 0 (never holdout).
    oof_path = bundle_path / "oof_predictions.parquet"
    oof_df = pd.read_parquet(oof_path) if oof_path.exists() else None
    fold0_comparison = compare_cluster_vs_supervised_fold0(
        X_train=X_train,
        y_train=y_train,
        fold_train=fold_train,
        ids_train=ids_train,
        oof_df=oof_df,
        chosen_k=chosen_k,
        seed=seed,
        n_init=n_init,
        max_null_rate=max_null_rate,
        skew_threshold=skew_threshold,
    )

    # Free large train matrices before holdout description.
    del X_train, audit_train

    # 5. Reload saved pipeline from disk and score HOLDOUT in predict-only mode + CPU bundle inference.
    saved_pipe: Pipeline = joblib.load(pipe_path)
    X_holdout_seg, audit_holdout = load_role_features_and_audit(db_path, "holdout", candidate_cols)
    X_holdout_sup, y_holdout_sup, ids_holdout_sup = load_bundle_features(bundle_path, role="holdout")

    assert np.array_equal(
        audit_holdout["sk_id_curr"].to_numpy(dtype=int),
        ids_holdout_sup.to_numpy(dtype=int),
    ), "Holdout sk_id_curr order mismatch between DuckDB v_holdout and bundle features"
    assert np.array_equal(
        audit_holdout["target"].to_numpy(dtype=int),
        y_holdout_sup.to_numpy(dtype=int),
    ), "Holdout target mismatch"

    sup_model = force_cpu(joblib.load(bundle_path / "model.joblib"))
    calibrator = joblib.load(bundle_path / "calibrator.joblib")
    p_raw_holdout = np.asarray(sup_model.predict_proba(X_holdout_sup)[:, 1], dtype="float64")
    p_cal_holdout = np.asarray(calibrator.predict(p_raw_holdout), dtype="float64")

    holdout_summary = describe_segments_and_audit(
        pipeline=saved_pipe,
        X_eval=X_holdout_seg,
        audit_df=audit_holdout,
        p_cal=p_cal_holdout,
        low_max=low_max,
        medium_max=medium_max,
        display_names=display_names,
    )

    chosen_sil = next(r["silhouette_20k"] for r in k_candidates if r["k"] == chosen_k)
    payload: dict[str, Any] = {
        "metadata": {
            "tag": tag,
            "data_version": db_meta["data_version"],
            "db_path": db_path.as_posix(),
            "bundle_version": bundle_meta["model_version"],
            "risk_policy_version": risk_policy.get("version"),
            "low_max": low_max,
            "medium_max": medium_max,
            "band_labels": dict(BAND_LABELS),
            "seed": seed,
            "n_init": n_init,
            "chosen_k": chosen_k,
            "chosen_silhouette_20k": chosen_sil,
            "max_null_rate": max_null_rate,
            "skew_threshold": skew_threshold,
            "n_train": seg_config["n_train"],
            "n_holdout": int(holdout_summary["n_rows"]),
            "n_candidate_features": len(candidate_cols),
            "n_kept_features": len(nf.kept_columns_),
            "n_dropped_null_features": len(nf.dropped_null_columns_),
            "n_log1p_features": len(sl.log_columns_),
            "kept_has_history_columns": kept_history,
            "artifact_pipeline_path": pipe_path.as_posix(),
            "git_sha": git_sha,
            "governance_rule": "segments describe; the calibrated PD decides",
            "disclaimer": (
                "Decision support only, not automatic approval or rejection. "
                f"'{BAND_LABELS[MEDIUM]}' indicates human review by a credit specialist, never a rejection."
            ),
        },
        "k_selection": {
            "candidates": k_candidates,
            "chosen_k": chosen_k,
            "reason": k_reason,
        },
        "fold0_comparison": fold0_comparison,
        "holdout_summary": holdout_summary,
    }

    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    md_path = reports_dir / f"segments_{tag}.md"
    json_path = reports_dir / f"segments_{tag}.json"
    md_path.write_text(render_segments_markdown(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fit train-only portfolio segments and write holdout report.")
    ap.add_argument("--tag", default=DEFAULT_TAG, help="Version tag for artifacts/segments/<tag> and reports/segments_<tag>.md")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB, help="Read-only DuckDB path")
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE, help="Saved supervised bundle directory")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Training config YAML")
    ap.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR, help="Output root for fitted segment pipeline")
    ap.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR, help="Output directory for Markdown/JSON report")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-init", type=int, default=5)
    ap.add_argument("--sample-size", type=int, default=20_000)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    payload = run_segmentation(
        tag=args.tag,
        db_path=args.db,
        bundle_path=args.bundle,
        config_path=args.config,
        artifacts_root=args.artifacts_dir,
        reports_dir=args.reports_dir,
        seed=args.seed,
        n_init=args.n_init,
        sample_size=args.sample_size,
    )
    meta = payload["metadata"]
    print(
        json.dumps(
            {
                "tag": meta["tag"],
                "chosen_k": meta["chosen_k"],
                "chosen_silhouette_20k": meta["chosen_silhouette_20k"],
                "n_train": meta["n_train"],
                "n_holdout": meta["n_holdout"],
                "n_kept_features": meta["n_kept_features"],
                "n_log1p_features": meta["n_log1p_features"],
                "fold0_comparison": payload["fold0_comparison"],
                "report_md": str(Path(args.reports_dir) / f"segments_{meta['tag']}.md"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    # Run through the imported module, so pickled transformers are recorded as
    # src.analysis.segments.* instead of __main__.* and load from any program.
    from src.analysis.segments import main as _imported_main

    raise SystemExit(_imported_main())
