"""Synthetic-only tests for the segment check helpers."""
import numpy as np
import pandas as pd

from src.analysis.segment_checks import best_jaccard, calibration_stats, s5_pos_check


def test_calibration_stats_flags_under_prediction():
    y = np.array([1] * 20 + [0] * 80)
    stats = calibration_stats(y, np.full(100, 0.10))
    assert np.isclose(stats["observed_over_expected"], 2.0)
    assert np.isclose(stats["z"], 10 / 3)


def test_best_jaccard_ignores_label_names():
    reference = np.array([0, 0, 1, 1])
    assert best_jaccard(reference, np.array([5, 5, 2, 2])) == {0: 1.0, 1: 1.0}
    assert best_jaccard(reference, np.array([0, 0, 0, 0])) == {0: 0.5, 1: 0.5}


def test_s5_pos_check_groups_by_tolerance(tmp_path):
    csv = tmp_path / "pos.csv"
    pd.DataFrame(
        {
            "SK_ID_PREV": [10, 20, 30],
            "SK_ID_CURR": [1, 2, 3],
            "MONTHS_BALANCE": [-1, -1, -20],
            "CNT_INSTALMENT_FUTURE": [0, 0, 0],
            "NAME_CONTRACT_STATUS": ["Active", "Active", "Active"],
            "SK_DPD": [500, 500, 500],
            "SK_DPD_DEF": [0, 120, 120],
        }
    ).to_csv(csv, index=False)
    out = s5_pos_check(pd.DataFrame({"sk_id_curr": [1, 2, 3], "target": [0, 1, 0]}), csv)
    assert [g["n"] for g in out["by_severity"]] == [1, 1, 0, 1]
