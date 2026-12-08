"""prepare_batch: row filtering, refusal of incomplete batches, applicants without history."""
from pathlib import Path

import pandas as pd
import pytest

from src.data.prepare_batch import HISTORY, filter_csv, prepare_batch

RAW = Path("data/raw")


def test_filter_csv_keeps_values_as_written(tmp_path):
    source, target = tmp_path / "in.csv", tmp_path / "out.csv"
    source.write_text("SK_ID_CURR,SK_ID_BUREAU,AMT\n1,10,0.10\n2,20,\n3,30,5\n", encoding="utf-8")
    kept = filter_csv(source, target, "SK_ID_CURR", {"1", "2"}, chunk=1)
    assert kept == {"10", "20"}
    assert target.read_text(encoding="utf-8").splitlines() == ["SK_ID_CURR,SK_ID_BUREAU,AMT", "1,10,0.10", "2,20,"]


def test_incomplete_batch_is_refused(tmp_path):
    (tmp_path / "application.csv").write_text("SK_ID_CURR\n1\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="bureau.csv"):
        prepare_batch(tmp_path)


@pytest.mark.skipif(not (RAW / "application_test.csv").exists(), reason="data/raw missing")
def test_applicants_without_any_history(tmp_path):
    pd.read_csv(RAW / "application_test.csv", nrows=3).to_csv(tmp_path / "application.csv", index=False)
    for table in HISTORY:
        pd.read_csv(RAW / f"{table}.csv", nrows=0).to_csv(tmp_path / f"{table}.csv", index=False)
    out = prepare_batch(tmp_path, log=lambda *_: None)
    assert len(out) == 3
    assert (out.filter(like="_has_history") == 0).all().all()
    expected = Path("data/processed_v2/application_test.parquet")
    if expected.exists():
        assert list(out.columns) == list(pd.read_parquet(expected).columns)
