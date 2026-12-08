"""Synthetic-only tests for the segment drift monitor."""
from src.analysis.segment_drift import compare_mix

BASE = {"S1": 5_000, "S2": 25_000, "S3": 20_000, "S4": 42_700, "S5": 300, "S6": 7_000}


def test_same_mix_is_stable():
    out = compare_mix(BASE, BASE)
    assert out["status"] == "stable" and out["psi"] < 1e-9


def test_small_segment_doubling_is_caught_even_when_psi_stays_low():
    out = compare_mix(BASE, {**BASE, "S5": 600})
    assert out["psi"] < 0.10 and out["status"] == "watch"
    assert [s["segment"] for s in out["segments"] if s["flagged"]] == ["S5"]


def test_large_shift_raises_alert():
    out = compare_mix(BASE, {**BASE, "S6": 40_000, "S4": 9_700})
    assert out["status"] == "alert"


def test_segment_absent_from_batch_counts_as_zero():
    batch = {k: v for k, v in BASE.items() if k != "S5"}
    s5 = compare_mix(BASE, batch)["segments"][4]
    assert s5["batch_n"] == 0 and s5["flagged"]
