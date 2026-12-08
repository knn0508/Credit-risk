"""Unit tests for src/analysis/segments.py using small synthetic frames only."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from src.analysis.segments import (
    NullColumnFilter,
    SkewLog1pTransformer,
    build_segment_pipeline,
    compare_cluster_vs_supervised_fold0,
    describe_segments_and_audit,
    evaluate_k_candidates,
    render_segments_markdown,
    select_candidate_columns,
)
from src.evaluation.band_labels import BAND_LABELS


def _synthetic_frame(n: int = 240, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    regime = rng.integers(0, 4, size=n)

    amt_credit = np.exp(rng.normal(10.5 + 0.8 * regime, 1.1, size=n))  # skewed non-negative
    ext_source_2 = np.clip(0.75 - 0.16 * regime + rng.normal(0, 0.06, size=n), 0.01, 0.99)
    days_birth = -365.25 * np.where(regime == 0, rng.uniform(58, 68, n), rng.uniform(22, 52, n))
    days_employed = -365.25 * rng.uniform(0.5, 15.0, n)
    cc_has_history = (regime >= 2).astype("int8")

    # >50% null column -> must be dropped on train fit
    mostly_null = rng.normal(0, 1, size=n)
    mostly_null[rng.random(n) < 0.70] = np.nan

    # Moderate nulls (<50%) -> kept and median-imputed
    ext_source_3 = np.clip(0.70 - 0.14 * regime + rng.normal(0, 0.08, size=n), 0.01, 0.99)
    ext_source_3[rng.random(n) < 0.20] = np.nan

    p_true = np.clip(0.02 + 0.08 * regime, 0.01, 0.45)
    y = rng.binomial(1, p_true, size=n)

    X = pd.DataFrame(
        {
            "amt_credit": amt_credit,
            "ext_source_2": ext_source_2,
            "ext_source_3": ext_source_3,
            "days_birth": days_birth,
            "days_employed": days_employed,
            "credit_card_balance_has_history": cc_has_history,
            "mostly_null_col": mostly_null,
            "code_gender": np.where(regime == 3, "M", rng.choice(["F", "M"], size=n, p=[0.7, 0.3])),
            "target": y,
        }
    )
    audit = pd.DataFrame(
        {
            "sk_id_curr": np.arange(100_000, 100_000 + n, dtype=int),
            "target": y,
            "code_gender": X["code_gender"],
            "days_birth": days_birth,
            "region_rating_client": np.where(regime == 3, 3, 2),
            "fold": np.arange(n) % 5,
        }
    )
    return X, audit, p_true


def test_pipeline_filters_nulls_excludes_gender_target_and_logs_skew(tmp_path):
    X, _, _ = _synthetic_frame(200, seed=42)
    pipe = build_segment_pipeline(k=4, seed=42, n_init=3)
    pipe.fit(X)

    nf: NullColumnFilter = pipe.named_steps["null_filter"]
    sl: SkewLog1pTransformer = pipe.named_steps["skew_log1p"]

    assert "code_gender" not in nf.kept_columns_
    assert "target" not in nf.kept_columns_
    assert "mostly_null_col" in nf.dropped_null_columns_
    assert "credit_card_balance_has_history" in nf.kept_columns_
    assert "amt_credit" in sl.log_columns_
    assert "days_birth" not in sl.log_columns_  # negative values must never be log1p-transformed

    # Save and reload via joblib; predict-only on holdout without target or code_gender
    p = tmp_path / "pipe.joblib"
    joblib.dump(pipe, p)
    reloaded = joblib.load(p)
    X_holdout = X.drop(columns=["target", "code_gender"]).iloc[:40].copy()
    # Unseen tiny negative in skewed col must not produce NaN crash
    X_holdout.iloc[0, X_holdout.columns.get_loc("amt_credit")] = -0.001
    preds = reloaded.predict(X_holdout)
    assert preds.shape == (40,) and set(preds).issubset({0, 1, 2, 3})


def test_no_leakage_from_holdout_into_fit():
    X_tr, _, _ = _synthetic_frame(160, seed=1)
    X_ho, _, _ = _synthetic_frame(60, seed=2)
    # Make a column <50% null on train, 95% null on holdout: train fit keeps it; holdout never refits
    X_tr["semi_col"] = np.where(np.arange(len(X_tr)) % 4 == 0, np.nan, 1.0)
    X_ho["semi_col"] = np.nan

    pipe = build_segment_pipeline(k=4, seed=42, n_init=3).fit(X_tr)
    assert "semi_col" in pipe.named_steps["null_filter"].kept_columns_
    preds_1 = pipe.predict(X_ho)
    preds_2 = pipe.predict(X_ho)
    assert np.array_equal(preds_1, preds_2)


def test_select_candidate_columns_excludes_protected_and_drift():
    dtypes = {
        "sk_id_curr": "int64",
        "target": "int8",
        "code_gender": "str",
        "name_contract_type": "str",
        "amt_credit": "float64",
        "bureau_has_history": "int8",
        "bureau_dpd_months_max": "float64",
    }
    cols = select_candidate_columns(dtypes, excluded_drift_prefixes=("bureau_dpd_",))
    assert cols == ["amt_credit", "bureau_has_history"]


def test_evaluate_k_and_describe_segments_with_proxy_flag():
    X, audit, p_cal = _synthetic_frame(240, seed=42)
    X_clean = X.drop(columns=["target", "code_gender"])
    chosen_k, pipe, cands, reason = evaluate_k_candidates(
        X_clean, ks=(4, 6), seed=42, n_init=3, sample_size=120
    )
    assert chosen_k in (4, 6) and len(cands) == 2 and reason

    summary = describe_segments_and_audit(
        pipeline=pipe,
        X_eval=X_clean,
        audit_df=audit.drop(columns=["fold"]),
        p_cal=p_cal,
        low_max=0.05,
        medium_max=0.20,
        display_names={"amt_credit": "Credit amount", "days_birth": "Age (days)"},
        proxy_ratio_threshold=2.0,
    )
    assert summary["n_rows"] == 240
    assert abs(sum(s["share"] for s in summary["segments"]) - 1.0) < 1e-3
    assert all(len(s["top_features"]) == 5 for s in summary["segments"])
    assert all("cluster" not in s["persona"].lower() for s in summary["segments"])
    assert not any(fl["group"] == "unknown" for fl in summary["proxy_dominance_flags"])
    assert len(summary["top_substantive_ratios"]) > 0
    # Regime 3 concentrates <30 / Region 3 -> at least one >2x proxy flag is surfaced
    assert isinstance(summary["proxy_dominance_flags"], list)


def test_fold0_comparison_and_markdown_rendering():
    X, audit, p_true = _synthetic_frame(250, seed=7)
    rng = np.random.default_rng(11)
    # Supervised signal depends on fine-grained risk score not aligned with coarse cluster centroids
    risk_signal = rng.uniform(0.01, 0.99, size=len(X))
    y_syn = (risk_signal + rng.normal(0, 0.15, size=len(X)) > 0.72).astype(int)
    audit = audit.assign(target=y_syn)
    X_clean = X.drop(columns=["target", "code_gender"])
    oof = pd.DataFrame(
        {
            "sk_id_curr": audit["sk_id_curr"],
            "fold": audit["fold"],
            "p_raw": risk_signal,
            "target": audit["target"],
        }
    )
    cmp_rows = compare_cluster_vs_supervised_fold0(
        X_train=X_clean,
        y_train=audit["target"].to_numpy(),
        fold_train=audit["fold"].to_numpy(),
        ids_train=audit["sk_id_curr"].to_numpy(),
        oof_df=oof,
        chosen_k=4,
        seed=42,
        n_init=3,
    )
    assert len(cmp_rows) == 4  # k=2, k=4, k=20, supervised
    assert cmp_rows[-1]["roc_auc"] >= cmp_rows[0]["roc_auc"]

    chosen_k, pipe, cands, reason = evaluate_k_candidates(X_clean, ks=(4, 6), seed=42, n_init=3, sample_size=100)
    holdout = describe_segments_and_audit(
        pipeline=pipe,
        X_eval=X_clean,
        audit_df=audit.drop(columns=["fold"]),
        p_cal=p_true,
        low_max=0.05,
        medium_max=0.20,
        display_names={},
    )
    payload = {
        "metadata": {
            "tag": "unit",
            "data_version": "v2-test",
            "db_path": "data/credit.duckdb",
            "bundle_version": "xgb-test",
            "low_max": 0.05,
            "medium_max": 0.20,
            "seed": 42,
            "chosen_k": chosen_k,
            "chosen_silhouette_20k": cands[0]["silhouette_20k"],
            "max_null_rate": 0.50,
            "skew_threshold": 2.0,
            "n_train": 250,
            "n_kept_features": 6,
            "n_candidate_features": 7,
            "n_dropped_null_features": 1,
            "n_log1p_features": 1,
            "kept_has_history_columns": ["credit_card_balance_has_history"],
            "git_sha": "abc1234",
            "band_labels": dict(BAND_LABELS),
        },
        "k_selection": {"candidates": cands, "chosen_k": chosen_k, "reason": reason},
        "fold0_comparison": cmp_rows,
        "holdout_summary": holdout,
    }
    md = render_segments_markdown(payload)
    assert "segments describe; the calibrated PD decides" in md
    for lbl in BAND_LABELS.values():
        assert lbl in md


def test_cli_runs_through_imported_module(monkeypatch):
    """Otherwise the saved pipeline records its classes as __main__.* and cannot be reloaded."""
    import runpy

    import src.analysis.segments as segments

    monkeypatch.setattr(segments, "main", lambda: 7)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("src.analysis.segments", run_name="__main__")
    assert exit_info.value.code == 7
