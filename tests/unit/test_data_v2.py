"""Agent 02 v2 aggregates: hand-computed values on synthetic CSVs + invariants on the real processed_v2 (if built)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import aggregate_v2 as A2
from src.data.build_v2 import attach_all

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "data" / "processed_v2"


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    pd.DataFrame({
        "SK_ID_PREV": [1, 1, 1, 1, 2, 3], "SK_ID_CURR": [1, 1, 1, 1, 2, 3],
        "NUM_INSTALMENT_VERSION": 1, "NUM_INSTALMENT_NUMBER": 1,
        "DAYS_INSTALMENT": [-30, -60, -200, -400, -400, 5],
        "DAYS_ENTRY_PAYMENT": [-32, -55, -190, -399, -400, 6],  # row 6 is in the future -> must be dropped
        "AMT_INSTALMENT": [100, 100, 100, 100, 100, 100], "AMT_PAYMENT": [100, 50, 100, 100, 100, 100],
    }).to_csv(d / "installments_payments.csv", index=False)
    pd.DataFrame({
        "SK_ID_PREV": [1, 1, 1, 1, 1], "SK_ID_CURR": [1, 1, 1, 1, 2],
        "MONTHS_BALANCE": [-1, -2, -5, -10, 3], "CNT_INSTALMENT": 10, "CNT_INSTALMENT_FUTURE": 5,
        "NAME_CONTRACT_STATUS": "Active", "SK_DPD": [0, 4, 0, 2, 9], "SK_DPD_DEF": [0, 0, 0, 1, 9],
    }).to_csv(d / "POS_CASH_balance.csv", index=False)
    pd.DataFrame({
        "SK_ID_PREV": [1, 1, 1], "SK_ID_CURR": [1, 1, 1], "MONTHS_BALANCE": [-1, -2, -8],
        "AMT_BALANCE": [500.0, 100.0, 300.0], "AMT_CREDIT_LIMIT_ACTUAL": [1000, 1000, 1000],
        "AMT_DRAWINGS_CURRENT": [10.0, 20.0, 30.0], "AMT_PAYMENT_TOTAL_CURRENT": [50.0, 50.0, 0.0],
        "AMT_INST_MIN_REGULARITY": [50.0, 50.0, 50.0], "SK_DPD": [0, 0, 3],
    }).to_csv(d / "credit_card_balance.csv", index=False)
    pd.DataFrame({
        "SK_ID_PREV": [1, 2, 3, 4], "SK_ID_CURR": [1, 1, 1, 2],
        "NAME_CONTRACT_STATUS": ["Approved", "Refused", "Refused", "Approved"],
        "DAYS_DECISION": [-100, -20, -500, -7], "AMT_APPLICATION": [1000, 400, 600, 50],
        "AMT_CREDIT": [900, 0, 0, 50], "AMT_ANNUITY": [10, 5, 5, 1], "CNT_PAYMENT": [12, 6, 6, 3],
    }).to_csv(d / "previous_application.csv", index=False)
    pd.DataFrame({
        "SK_ID_CURR": [1, 1, 1, 2], "SK_ID_BUREAU": [10, 11, 12, 13],
        "CREDIT_ACTIVE": ["Active", "Closed", "Active", "Closed"], "DAYS_CREDIT": [-100, -300, -50, -10],
        "CREDIT_DAY_OVERDUE": [0, 0, 7, 0], "AMT_CREDIT_SUM": [1000.0, 500.0, 200.0, 10.0],
        "AMT_CREDIT_SUM_DEBT": [400.0, 0.0, 100.0, 0.0], "AMT_CREDIT_SUM_OVERDUE": [0.0, 0.0, 5.0, 0.0],
        "AMT_CREDIT_MAX_OVERDUE": [np.nan, 0.0, 9.0, np.nan], "CNT_CREDIT_PROLONG": [0, 1, 0, 0],
        "AMT_ANNUITY": [np.nan, 10.0, 3.0, np.nan], "AMT_CREDIT_SUM_LIMIT": [np.nan, 0.0, 50.0, np.nan],
    }).to_csv(d / "bureau.csv", index=False)
    return d


@pytest.fixture(scope="module")
def con():
    return A2.connect(threads=1, memory_limit="500MB")


def test_installments_windows_trend_and_future_excluded(con, raw):
    df, reg = A2.agg_installments(con, str(raw / "installments_payments.csv"))
    assert df.index.is_unique and 3 not in df.index  # customer 3 has only a future row
    r = df.loc[1]
    assert (r.w_inst_3m_cnt, r.w_inst_6m_cnt, r.w_inst_12m_cnt) == (2, 2, 3)  # 3m = due >= -90d
    assert r.w_inst_6m_late_cnt == 1 and r.w_inst_6m_late_rate == 0.5
    assert r.w_inst_6m_late_days_mean == 2.5 and r.w_inst_6m_late_days_max == 5
    assert r.w_inst_6m_pay_ratio == pytest.approx(0.75) and r.w_inst_6m_underpaid_rate == 0.5
    assert r.trend_inst_late_rate_diff == pytest.approx(0.5 - 1.0)  # recent 0.5, earlier (-200 due) 1.0
    r2 = df.loc[2]  # only an old instalment: counts 0, rates NaN
    assert r2.w_inst_12m_cnt == 0 and np.isnan(r2.w_inst_12m_late_rate)
    assert {x["group"] for x in reg} == {"w", "trend"}


def test_pos_cash(con, raw):
    df, _ = A2.agg_pos(con, str(raw / "POS_CASH_balance.csv"))
    r = df.loc[1]
    assert (r.w_pos_3m_cnt, r.w_pos_6m_cnt, r.w_pos_12m_cnt) == (2, 3, 4)
    assert r.w_pos_3m_dpd_cnt == 1 and r.w_pos_3m_dpd_rate == 0.5 and r.w_pos_12m_dpd_def_cnt == 1
    assert r.w_pos_12m_dpd_max == 4
    assert r.trend_pos_dpd_rate_diff == pytest.approx(0.5 - 1 / 2)  # earlier months 4..12: rows -5 (0), -10 (2)
    assert 2 not in df.index  # only a positive MONTHS_BALANCE


def test_credit_card(con, raw):
    df, _ = A2.agg_credit_card(con, str(raw / "credit_card_balance.csv"))
    r = df.loc[1]
    assert r.w_cc_3m_cnt == 2 and r.w_cc_3m_util == pytest.approx(600 / 2000)
    assert r.w_cc_12m_util == pytest.approx(900 / 3000) and r.w_cc_12m_dpd_cnt == 1
    assert r.w_cc_3m_pay_ratio == pytest.approx(1.0) and r.w_cc_6m_drawings_sum == 30
    assert r.trend_cc_util_diff == pytest.approx(0.3 - 0.3)


def test_prev_status(con, raw):
    df, _ = A2.agg_prev_status(con, str(raw / "previous_application.csv"))
    r = df.loc[1]
    assert r.prevst_approved_cnt == 1 and r.prevst_refused_cnt == 2 and r.prevst_refused_cnt_1y == 1
    assert r.prevst_refused_amt_application_sum == 1000 and r.prevst_refused_days_since_last == 20
    assert r.prevst_refused_days_since_first == 500 and r.prevst_approved_credit_to_application == pytest.approx(0.9)
    assert r.prevst_refused_share == pytest.approx(2 / 3) and r.prevst_last_decision_refused == 1
    assert df.loc[2].prevst_refused_cnt == 0 and pd.isna(df.loc[2].prevst_refused_days_since_last)


def test_bureau_active_closed(con, raw):
    df, _ = A2.agg_bureau_ac(con, str(raw / "bureau.csv"))
    r = df.loc[1]
    assert r.bureauac_active_cnt == 2 and r.bureauac_closed_cnt == 1
    assert r.bureauac_active_debt_sum == 500 and r.bureauac_active_util == pytest.approx(500 / 1200)
    assert r.bureauac_active_overdue_cnt == 1 and r.bureauac_active_day_overdue_max == 7
    assert r.bureauac_closed_days_since_last == 300 and r.bureauac_active_days_since_last == 50
    assert not any("bureau_balance" in c or "months" in c for c in df.columns)


def test_attach_all_keeps_rows_and_keys_and_is_deterministic(raw):
    base = pd.DataFrame({"sk_id_curr": [1, 2, 3, 4], "x": [1.0, 2.0, 3.0, 4.0], "target": [0, 1, 0, 1]})
    te = pd.DataFrame({"sk_id_curr": [5, 6], "x": [5.0, 6.0]})
    outs = []
    for _ in range(2):
        con = A2.connect(threads=1, memory_limit="500MB")
        a, b, reg, stats = attach_all(base.copy(), te.copy(), raw, con, log=lambda *_: None)
        outs.append((a, b))
        assert len(a) == 4 and len(b) == 2 and a.sk_id_curr.is_unique and b.sk_id_curr.is_unique
        assert list(a.columns[:3]) == ["sk_id_curr", "x", "target"]
        assert [r["column"] for r in reg] == list(a.columns[3:])
        # counts of customers with no rows are 0 (int), never NaN
        assert a.loc[a.sk_id_curr == 4, "w_inst_3m_cnt"].item() == 0
        assert not a.w_inst_3m_cnt.isna().any()
        assert stats["installments_payments"]["agg_ids_outside_application"] == 0
    pd.testing.assert_frame_equal(outs[0][0], outs[1][0])
    pd.testing.assert_frame_equal(outs[0][1], outs[1][1])


def test_column_naming_groups():
    con = A2.connect(threads=1, memory_limit="200MB")
    assert A2.WIN_D == {3: 90, 6: 180, 12: 365}
    assert all(f.__module__ == "src.data.aggregate_v2" for _, f in A2.AGGREGATORS.values())


# ---- real processed_v2 (skipped when not built) ----
needs_v2 = pytest.mark.skipif(not (V2 / "application_train.parquet").exists(), reason="processed_v2 not built")


@needs_v2
def test_v2_real_invariants():
    base_tr = pd.read_parquet(ROOT / "data/processed/application_train.parquet")
    base_te = pd.read_parquet(ROOT / "data/processed/application_test.parquet")
    tr, te = pd.read_parquet(V2 / "application_train.parquet"), pd.read_parquet(V2 / "application_test.parquet")
    new = json.loads((V2 / "new_columns.json").read_text())
    names = [c for g in new.values() for c in g]
    assert set(new) == {"w", "trend", "prevst", "bureauac"} and len(names) == len(set(names))
    assert len(tr) == len(base_tr) == 307511 and len(te) == len(base_te) == 48744
    assert tr.sk_id_curr.is_unique and te.sk_id_curr.is_unique
    assert list(tr.columns[:base_tr.shape[1]]) == list(base_tr.columns)
    pd.testing.assert_frame_equal(tr[base_tr.columns], base_tr, check_exact=True)
    pd.testing.assert_frame_equal(te[base_te.columns], base_te, check_exact=True)
    assert set(tr.columns) - set(base_tr.columns) == set(names) == set(te.columns) - set(base_te.columns)
    assert tr.target.sum() == base_tr.target.sum()
    assert not np.isinf(tr[names].to_numpy(float)).any()
    # bureau_balance-derived columns are not part of the new set (decisions/0003)
    assert not [c for c in names if "months_count" in c or "dpd_months" in c or "has_bb" in c]
    # no future leakage: counts are non-negative ints; shares/rates within [0, 1] (except pay ratios / diffs)
    for c in names:
        if c.endswith("_cnt") or c.endswith("_cnt_1y"):
            assert tr[c].min() >= 0 and not tr[c].isna().any()
        if c.endswith("_late_rate") or c.endswith("_dpd_rate") or c.endswith("_share") or c.endswith("_underpaid_rate"):
            assert tr[c].dropna().between(0, 1).all(), c
    for c in names:
        if "days_since" in c:
            assert tr[c].dropna().min() >= 0, c  # only past dates
