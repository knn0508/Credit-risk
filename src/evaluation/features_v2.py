"""Feature matrix for v2 bundles (DuckDB processed_v2) built with the SAME code path as training
(src.models.data_source.load_train_db: xy_from_df -> add_ft (stateless) -> + v2 columns -> finish), in bundle feature order.
role='train' reads v_train only; role='holdout' reads v_holdout only (final report, D2, once)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load_features(bundle: Path, role: str = "train"):
    from src.data import db
    from src.models import protocol
    from src.models.data_source import V2_PREFIXES, finish
    from src.models.train_baseline import xy_from_df
    assert role in ("train", "holdout")
    cfg = protocol.load_config()
    bundle = Path(bundle)
    names = json.loads((bundle / "feature_names.json").read_text())
    split = json.loads((bundle / "split.json").read_text())
    raw = db.load_split(role)
    raw.columns = [c.lower() for c in raw.columns]
    raw = raw.drop(columns=[c for c in ("fold",) if c in raw.columns])
    v2_all = [c for c in raw.columns if c.startswith(V2_PREFIXES)]
    X, y, ids = xy_from_df(raw.drop(columns=v2_all), cfg)
    X = pd.concat([X, raw[[c for c in v2_all if c in names]]], axis=1)
    X = finish(X, cfg.get("feature_groups"), list(cfg.get("drop_features") or []))
    miss = [c for c in names if c not in X.columns]
    assert not miss, f"missing features: {miss[:5]}"
    assert ids.is_unique
    if role == "train":
        assert not set(ids) & set(split["holdout_ids"]), "train rows overlap holdout ids"
    else:
        assert len(ids) == len(split["holdout_ids"]) and set(ids) == set(split["holdout_ids"]), "holdout ids != split.json"
        assert not set(ids) & set(split["train_ids"]), "holdout overlaps train ids"
    return X[names].reset_index(drop=True), y.reset_index(drop=True), ids.reset_index(drop=True)
