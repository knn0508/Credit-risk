"""DuckDB store: parity with processed_v2 parquet, split identical to protocol, no target in test, idempotent rebuild."""
import json
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from src.data import db

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "data" / "processed_v2"
REF = ROOT / "artifacts/models/xgb-20261125-e5bb45f/split.json"
pytestmark = pytest.mark.skipif(not (V2 / "application_train.parquet").exists(), reason="processed_v2 not built")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    p = tmp_path_factory.mktemp("db") / "t.duckdb"
    meta = db.build(V2, p, log=lambda *_: None)
    return p, meta


def test_counts_and_split_sizes(built):
    p, meta = built
    con = duckdb.connect(str(p), read_only=True)
    q = lambda s: con.execute(s).fetchall()
    assert q("select count(*) from application_train")[0][0] == 307511
    assert q("select count(*) from application_test")[0][0] == 48744
    assert q("select count(*) from v_train")[0][0] == 246008 and q("select count(*) from v_holdout")[0][0] == 61503
    assert sorted(q("select fold, count(*) from split where role='train' group by 1")) == [(0, 49202), (1, 49202), (2, 49202), (3, 49201), (4, 49201)]
    assert q("select count(*) from split where role='holdout' and fold is not null")[0][0] == 0
    assert q("select count(*) from split where role='train' and fold is null")[0][0] == 0
    assert q("select count(distinct sk_id_curr) from split")[0][0] == 307511
    assert meta["data_version"].startswith("v2-")


def test_no_target_in_test_and_not_joinable(built):
    p, _ = built
    con = duckdb.connect(str(p), read_only=True)
    assert "target" not in [r[0] for r in con.execute("describe application_test").fetchall()]
    assert con.execute("select count(*) from split s join application_test t using (sk_id_curr)").fetchone()[0] == 0  # split holds train ids only


def test_split_matches_reference_protocol(built):
    p, _ = built
    s = db.load_table("split", db_path=p)
    if REF.exists():
        ref = json.loads(REF.read_text())
        assert sorted(s[s.role == "train"].sk_id_curr) == ref["train_ids"]
        assert sorted(s[s.role == "holdout"].sk_id_curr) == ref["holdout_ids"]


def test_parity_with_parquet(built):
    p, _ = built
    tr, te = pd.read_parquet(V2 / "application_train.parquet"), pd.read_parquet(V2 / "application_test.parquet")
    pd.testing.assert_frame_equal(db.load_table("application_train", db_path=p), tr, check_exact=True)
    pd.testing.assert_frame_equal(db.load_table("application_test", db_path=p), te, check_exact=True)
    sub = db.load_table("application_train", ["sk_id_curr", "target", "ext_source_1"], db_path=p)
    pd.testing.assert_frame_equal(sub, tr[["sk_id_curr", "target", "ext_source_1"]], check_exact=True)
    a, b = db.load_split("train", p), db.load_split("holdout", p)
    assert len(a) == 246008 and len(b) == 61503 and set(a.sk_id_curr).isdisjoint(b.sk_id_curr)
    assert list(a.columns) == list(tr.columns) + ["fold"] and list(b.columns) == list(tr.columns)
    pd.testing.assert_frame_equal(a.drop(columns="fold"), tr[tr.sk_id_curr.isin(set(a.sk_id_curr))].reset_index(drop=True), check_exact=True)  # original row order kept


def test_refuses_overwrite_and_rebuild_is_idempotent(built, tmp_path):
    p, meta = built
    with pytest.raises(FileExistsError):
        db.build(V2, p, log=lambda *_: None)
    m2 = db.build(V2, p, force=True, log=lambda *_: None)
    assert {k: v for k, v in m2.items() if k != "built_at_utc"} == {k: v for k, v in meta.items() if k != "built_at_utc"}
    s1 = db.load_table("split", db_path=p)
    db.build(V2, p, force=True, log=lambda *_: None)
    pd.testing.assert_frame_equal(s1, db.load_table("split", db_path=p))
