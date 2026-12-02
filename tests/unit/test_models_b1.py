import json
import os

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.data import db
from src.models import ablate, data_source, protocol


def _make_db(path, n=400, seed=0):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({"sk_id_curr": np.arange(5000, 5000 + n), "target": (r.random(n) < 0.15).astype(int),
                       "a": r.normal(size=n), "bureau_amt_annuity_sum": r.normal(size=n),
                       "w_x_3m": r.normal(size=n), "trend_y": r.normal(size=n), "bureauac_active_annuity_sum": r.normal(size=n)})
    split, _ = db.make_split_labels(df, 42, 0.2, 5)
    con = duckdb.connect(str(path))
    for nm, d in (("application_train", df), ("split", split)):
        con.register("_d", d)
        con.execute(f"CREATE TABLE {nm} AS SELECT * FROM _d")
        con.unregister("_d")
    con.execute("CREATE TABLE meta (key VARCHAR, value VARCHAR)")
    con.execute("INSERT INTO meta VALUES ('dtypes_train', ?), ('dtypes_test', ?)",
                [json.dumps({c: str(t) for c, t in df.dtypes.items()})] * 2)
    con.execute("CREATE VIEW v_train AS SELECT a.*, s.fold FROM application_train a JOIN split s USING (sk_id_curr) "
                "WHERE s.role = 'train' ORDER BY s.ord")
    con.close()
    return df


CFG = {"random_seed": 42, "cv_folds": 5, "holdout_size": 0.2, "id_col": "sk_id_curr", "target_col": "target",
       "excluded_protected_features": [], "use_ft": False, "excluded_drift_prefixes": ["bureau_amt_annuity_", "bureauac_active_annuity_"]}


def test_select_v2_defaults_and_drift():
    cols = ["a", "w_1", "trend_1", "prevst_1", "bureauac_active_annuity_sum", "bureauac_n"]
    assert data_source.select_v2(cols, [], []) == []
    assert data_source.select_v2(cols, ["w_", "bureauac_"], [], ["bureauac_active_annuity_"]) == ["w_1", "bureauac_n"]
    assert data_source.select_v2(cols, ["w_", "trend_"], ["trend_"]) == ["w_1"]
    with pytest.raises(ValueError):
        data_source.select_v2(cols, ["zzz_"], [])


def test_db_loader_train_only_protocol_and_prefixes(tmp_path):
    p = tmp_path / "t.duckdb"
    df = _make_db(p)
    X, y, ids, fold, split = data_source.load_train_db(CFG, db_path=p)
    assert len(X) == len(split["train_ids"]) and not set(ids) & set(split["holdout_ids"])
    assert list(X.columns) == ["a"]                      # v2 off by default, drift prefixes excluded
    assert set(fold) == {0, 1, 2, 3, 4}
    X2, *_ = data_source.load_train_db(CFG, include_prefixes=["w_", "bureauac_"], db_path=p)
    assert list(X2.columns) == ["a", "w_x_3m"]           # annuity drift col stays excluded even if prefix included
    X3, *_ = data_source.load_train_db(CFG, include_prefixes=["w_"], drop=["a"], db_path=p)
    assert list(X3.columns) == ["w_x_3m"]
    ref = protocol.make_split(df.sk_id_curr, df.target, 42, 0.2)
    assert split == ref


def test_assert_protocol_detects_wrong_folds(tmp_path):
    p = tmp_path / "t.duckdb"
    _make_db(p)
    X, y, ids, fold, split = data_source.load_train_db(CFG, db_path=p)
    bad = (fold + 1) % 5
    with pytest.raises(AssertionError):
        data_source.assert_protocol(CFG, ids, y, bad, p)


def test_feature_groups_hook_and_missing_drop(monkeypatch):
    import src.features as F
    X = pd.DataFrame({"ext_source_1": [0.1, 0.2], "ext_source_2": [0.3, 0.4], "ext_source_3": [0.5, 0.6]})
    seen = {}

    def fake(df, groups):
        seen["g"] = groups
        return df.assign(ft_new=1.0) if groups else df
    monkeypatch.setattr(F, "add_feature_groups", fake)
    X2 = data_source.finish(X, ["ext_weighted"], ["ext_source_1"])
    assert seen["g"] == ["ext_weighted"] and list(X2.columns) == ["ext_source_2", "ext_source_3", "ft_new"]  # əlavə drop-dan əvvəl
    assert data_source.finish(X, [], []).equals(X)
    with pytest.raises(SystemExit):
        data_source.finish(X, [], ["nope"])


def test_variants_registry():
    v = ablate.variants()
    assert len(v) == 1 + 5 + 6 + 11 + 0 or len(v) > 20
    assert "add_w_" in v and "cand_add_all" in v and v["B1"] == {}


def test_delta_decide():
    r = {"runs": [{"seed": 42, "roc_auc": 0.790, "pr_auc": 0.280}]}
    b = {"runs": [{"seed": 42, "roc_auc": 0.788, "pr_auc": 0.279}]}
    d = ablate.delta(r, b, [42])
    assert abs(d["d_auc"] - 0.002) < 1e-9 and ablate.decide(d) == "accept"
    assert ablate.decide({"d_auc": 0.0012, "d_pr": -0.001}) == "reject"
    assert ablate.decide({"d_auc": -0.00005, "d_pr": 0.0035}) == "accept"
    assert ablate.decide({"d_auc": -0.0005, "d_pr": 0.0035}) == "reject"


def test_gpu_lock(tmp_path):
    lock = tmp_path / "gpu.lock"
    with ablate.gpu_lock(str(lock), wait=0, tries=1):
        assert lock.exists()
        with pytest.raises(SystemExit):
            with ablate.gpu_lock(str(lock), wait=0, tries=1):
                pass
        assert lock.exists()  # ikinci cəhd kilidi silməməlidir
    assert not lock.exists()
