"""Experiment data source (Phase B1). DuckDB (data/credit.duckdb, role='train' rows only) or parquet.
v2 raw columns (prefixes w_, trend_, prevst_, bureauac_) are OFF by default; --include-prefixes turns groups on.
decisions/0007/0003: cfg excluded_drift_prefixes always apply (also to included v2 columns).
Column order: v1 columns, ft_ columns, selected v2 columns, candidate feature groups (v1 order identical to the old path).
Holdout rows are never loaded as features; only (sk_id_curr, target) of all rows is read to re-derive the protocol split for the assertion."""
import argparse

import numpy as np
import pandas as pd

from . import protocol
from .train_baseline import xy_from_df

V2_PREFIXES = ("w_", "trend_", "prevst_", "bureauac_")


def add_data_args(ap: argparse.ArgumentParser):
    ap.add_argument("--source", choices=["parquet", "db"], default="parquet")
    ap.add_argument("--feature-groups", nargs="*", default=None, help="src.features.FEATURE_GROUPS qrupları")
    ap.add_argument("--include-prefixes", nargs="*", default=[], help=f"v2 prefiksləri: {V2_PREFIXES}")
    ap.add_argument("--exclude-prefixes", nargs="*", default=[])
    ap.add_argument("--drop", nargs="*", default=[], help="xaric ediləcək feature-lar (ablation)")


def select_v2(cols, include, exclude, drift_prefixes=()):
    """v2 sütunlarından seçilənlər (sıra qorunur); drift prefiksləri həmişə xaric."""
    inc, exc, drift = tuple(include or ()), tuple(exclude or ()), tuple(drift_prefixes or ())
    bad = [p for p in inc if p not in V2_PREFIXES]
    if bad:
        raise ValueError(f"naməlum v2 prefiks: {bad}; mümkün: {V2_PREFIXES}")
    out = [c for c in cols if c.startswith(V2_PREFIXES) and inc and c.startswith(inc)]
    return [c for c in out if not (exc and c.startswith(exc)) and not (drift and c.startswith(drift))]


def finish(X: pd.DataFrame, groups, drop):
    from src.features import add_feature_groups
    X = add_feature_groups(X, groups or [])  # drop-dan əvvəl
    miss = [c for c in drop if c not in X.columns]
    if miss:
        raise SystemExit(f"drop sütunları yoxdur: {miss}")
    return X.drop(columns=list(dict.fromkeys(drop)))


def assert_protocol(cfg: dict, ids: pd.Series, y: pd.Series, fold: np.ndarray, db_path=None) -> dict:
    """DB split/fold-ları mövcud protokolla eyni olmalıdır (make_split + cv_folds). Qaytarır: split dict."""
    from src.data import db
    full = db.load_table("application_train", columns=[cfg["id_col"], cfg["target_col"]], db_path=db_path)
    split = protocol.make_split(full[cfg["id_col"]], full[cfg["target_col"]], cfg["random_seed"], cfg["holdout_size"])
    assert sorted(int(i) for i in ids) == split["train_ids"], "DB train rows != protocol train_ids"
    tr_order = ids.isin(set(split["train_ids"])).to_numpy()
    assert tr_order.all()
    exp = np.empty(len(y), dtype=int)
    for k, _, b in protocol.cv_folds(np.asarray(y), cfg["random_seed"], cfg["cv_folds"]):
        exp[b] = k
    assert (exp == np.asarray(fold, dtype=int)).all(), "DB folds != protocol cv_folds"
    return split


def load_train_db(cfg: dict, include_prefixes=(), exclude_prefixes=(), feature_groups=None, drop=(), db_path=None):
    """Qaytarır X, y, ids, fold, split — YALNIZ role='train' sətirləri."""
    from src.data import db
    raw = db.load_split("train", db_path=db_path)
    raw.columns = [c.lower() for c in raw.columns]
    fold = raw.pop("fold").to_numpy(dtype=int)
    v2_all = [c for c in raw.columns if c.startswith(V2_PREFIXES)]
    v2_sel = select_v2(v2_all, include_prefixes, exclude_prefixes, cfg.get("excluded_drift_prefixes"))
    X, y, ids = xy_from_df(raw.drop(columns=v2_all), cfg)
    X = pd.concat([X, raw[v2_sel]], axis=1)
    X = finish(X, feature_groups if feature_groups is not None else cfg.get("feature_groups"),
               list(dict.fromkeys([*drop, *(cfg.get("drop_features") or [])])))
    split = assert_protocol(cfg, ids, y, fold, db_path)
    return X.reset_index(drop=True), y.reset_index(drop=True), ids.reset_index(drop=True), fold, split


def load_train(cfg: dict, source="parquet", include_prefixes=(), exclude_prefixes=(), feature_groups=None, drop=(), db_path=None):
    """Hər iki mənbə üçün eyni qaytarış: X, y, ids, fold|None, split (train hissəsi)."""
    if source == "db":
        return load_train_db(cfg, include_prefixes, exclude_prefixes, feature_groups, drop, db_path)
    if include_prefixes:
        raise SystemExit("--include-prefixes yalnız --source db ilə (v2 sütunları parquet-də yoxdur)")
    from .train_baseline import load_xy
    X, y, ids = load_xy(cfg)
    X = finish(X, feature_groups if feature_groups is not None else cfg.get("feature_groups"),
               list(dict.fromkeys([*drop, *(cfg.get("drop_features") or [])])))
    split = protocol.make_split(ids, y, cfg["random_seed"], cfg["holdout_size"])
    tr = ids.isin(set(split["train_ids"])).to_numpy()
    return (X[tr].reset_index(drop=True), y[tr].reset_index(drop=True), ids[tr].reset_index(drop=True), None, split)
