"""v2 SK_ID_CURR-level aggregates (past data only): windows, trend, previous_application status split, bureau active/closed.

DuckDB SQL over the raw CSVs (chunk-free but memory-limited; installments 13.6M rows never enter pandas).
Each `agg_*` function takes (con, csv_path) and returns (frame indexed by SK_ID_CURR, registry) where
registry = [{"column", "group", "source_table", "desc", "fill0"}] (fill0 = true count -> 0 for customers without rows).

Leakage guard: every base view keeps only rows with DAYS_* <= 0 / MONTHS_BALANCE <= 0 (nothing after the application).
bureau_balance-derived columns are NOT used here (decisions/0003). TARGET is never read.
Window convention (relative to the application, installments by instalment due date):
  3m = DAYS_INSTALMENT >= -90 | MONTHS_BALANCE >= -3 ; 6m = -180 | -6 ; 12m = -365 | -12.
Trend: recent = last 3m, earlier = months 4..12 (installments: days -365..-91).
"""
import duckdb
import pandas as pd

KEY = "SK_ID_CURR"
WIN_M = (3, 6, 12)
WIN_D = {3: 90, 6: 180, 12: 365}


def connect(threads=4, memory_limit="3GB", temp_dir=None):
    con = duckdb.connect()
    con.execute(f"SET threads={int(threads)}")
    con.execute(f"SET memory_limit='{memory_limit}'")
    if temp_dir:
        con.execute(f"SET temp_directory='{temp_dir}'")
    return con


def _run(con, view_sql, cols, group="", table=""):
    """cols: list of (name, sql_expr, desc, fill0). Returns (df indexed by KEY, registry)."""
    sel = ",\n  ".join(f"{e} AS {n}" for n, e, _, _ in cols)
    df = con.execute(f"WITH v AS ({view_sql}) SELECT {KEY}, {sel} FROM v GROUP BY {KEY} ORDER BY {KEY}").fetchdf()
    df = df.set_index(KEY)
    for n, _, _, fill0 in cols:  # no pandas nullable dtypes downstream: counts stay int (filled later), the rest float64 with NaN
        if not fill0:
            df[n] = df[n].astype("float64")
    df.index = df.index.astype("int64")
    reg = [{"column": n, "group": group, "source_table": table, "desc": d, "fill0": f} for n, _, d, f in cols]
    return df, reg


def _div(a, b):
    return f"({a}) / NULLIF(({b}), 0)"


def _win_cond(col, m, kind):
    return f"{col} >= -{WIN_D[m]}" if kind == "days" else f"{col} >= -{m}"


def _recent_earlier(col, kind):
    if kind == "days":
        return f"{col} >= -90", f"{col} < -90 AND {col} >= -365"
    return f"{col} >= -3", f"{col} < -3 AND {col} >= -12"


# ---------------------------------------------------------------- installments_payments
def agg_installments(con, path):
    view = f"""SELECT SK_ID_CURR, DAYS_INSTALMENT AS d,
        AMT_INSTALMENT AS ai, COALESCE(AMT_PAYMENT, 0) AS ap,
        CASE WHEN DAYS_ENTRY_PAYMENT IS NOT NULL THEN GREATEST(DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT, 0) END AS late_days,
        CASE WHEN DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT THEN 1 ELSE 0 END AS late,
        CASE WHEN COALESCE(AMT_PAYMENT, 0) < AMT_INSTALMENT - 0.01 THEN 1 ELSE 0 END AS under
      FROM read_csv_auto('{path}')
      WHERE DAYS_INSTALMENT <= 0 AND (DAYS_ENTRY_PAYMENT IS NULL OR DAYS_ENTRY_PAYMENT <= 0)"""
    cols = []
    for m in WIN_M:
        f = _win_cond("d", m, "days")
        p = f"w_inst_{m}m"
        cols += [
            (f"{p}_cnt", f"COUNT(*) FILTER (WHERE {f})", f"Instalments due in last {m} months", True),
            (f"{p}_late_cnt", f"COUNT(*) FILTER (WHERE {f} AND late = 1)", f"Instalments paid after due date, last {m}m", True),
            (f"{p}_late_rate", _div(f"COUNT(*) FILTER (WHERE {f} AND late = 1)", f"COUNT(*) FILTER (WHERE {f})"),
             f"Late instalments / instalments due, last {m}m", False),
            (f"{p}_late_days_mean", f"AVG(late_days) FILTER (WHERE {f})", f"Mean days paid after due (0 if on time), last {m}m", False),
            (f"{p}_late_days_max", f"MAX(late_days) FILTER (WHERE {f})", f"Max days paid after due date, last {m}m", False),
            (f"{p}_pay_ratio", _div(f"SUM(ap) FILTER (WHERE {f})", f"SUM(ai) FILTER (WHERE {f})"),
             f"Sum paid / sum instalment amount, last {m}m (missing payment = 0)", False),
            (f"{p}_underpaid_rate", _div(f"COUNT(*) FILTER (WHERE {f} AND under = 1)", f"COUNT(*) FILTER (WHERE {f})"),
             f"Share of instalments paid below the instalment amount, last {m}m", False),
        ]
    r, e = _recent_earlier("d", "days")
    lr = lambda c: _div(f"COUNT(*) FILTER (WHERE {c} AND late = 1)", f"COUNT(*) FILTER (WHERE {c})")
    ld = lambda c: f"AVG(late_days) FILTER (WHERE {c})"
    pr = lambda c: _div(f"SUM(ap) FILTER (WHERE {c})", f"SUM(ai) FILTER (WHERE {c})")
    tcols = [
        ("trend_inst_late_rate_diff", f"({lr(r)}) - ({lr(e)})", "Late-rate last 3m minus late-rate months 4-12 (installments)", False),
        ("trend_inst_late_rate_ratio", f"(({lr(r)}) + 0.01) / (({lr(e)}) + 0.01)", "Smoothed (+0.01) late-rate ratio last 3m / months 4-12", False),
        ("trend_inst_late_days_diff", f"({ld(r)}) - ({ld(e)})", "Mean days-late last 3m minus months 4-12", False),
        ("trend_inst_pay_ratio_diff", f"({pr(r)}) - ({pr(e)})", "Payment ratio last 3m minus months 4-12", False),
    ]
    a, ra = _run(con, view, cols, "w", "installments_payments")
    b, rb = _run(con, view, tcols, "trend", "installments_payments")
    return a.join(b), ra + rb


# ---------------------------------------------------------------- POS_CASH_balance
def agg_pos(con, path):
    view = f"""SELECT SK_ID_CURR, MONTHS_BALANCE AS m, SK_DPD AS dpd, SK_DPD_DEF AS dpdd
      FROM read_csv_auto('{path}') WHERE MONTHS_BALANCE <= 0"""
    cols = []
    for k in WIN_M:
        f = _win_cond("m", k, "months")
        p = f"w_pos_{k}m"
        cols += [
            (f"{p}_cnt", f"COUNT(*) FILTER (WHERE {f})", f"POS monthly rows in last {k} months", True),
            (f"{p}_dpd_cnt", f"COUNT(*) FILTER (WHERE {f} AND dpd > 0)", f"POS months with SK_DPD>0, last {k}m", True),
            (f"{p}_dpd_rate", _div(f"COUNT(*) FILTER (WHERE {f} AND dpd > 0)", f"COUNT(*) FILTER (WHERE {f})"),
             f"POS share of months with SK_DPD>0, last {k}m", False),
            (f"{p}_dpd_def_cnt", f"COUNT(*) FILTER (WHERE {f} AND dpdd > 0)", f"POS months with SK_DPD_DEF>0, last {k}m", True),
            (f"{p}_dpd_max", f"MAX(dpd) FILTER (WHERE {f})", f"POS max SK_DPD, last {k}m", False),
            (f"{p}_dpd_mean", f"AVG(dpd) FILTER (WHERE {f})", f"POS mean SK_DPD, last {k}m", False),
        ]
    r, e = _recent_earlier("m", "months")
    rate = lambda c: _div(f"COUNT(*) FILTER (WHERE {c} AND dpd > 0)", f"COUNT(*) FILTER (WHERE {c})")
    tcols = [
        ("trend_pos_dpd_rate_diff", f"({rate(r)}) - ({rate(e)})", "POS dpd-month rate last 3m minus months 4-12", False),
        ("trend_pos_dpd_rate_ratio", f"(({rate(r)}) + 0.01) / (({rate(e)}) + 0.01)", "Smoothed (+0.01) POS dpd-rate ratio last 3m / months 4-12", False),
        ("trend_pos_dpd_mean_diff", f"(AVG(dpd) FILTER (WHERE {r})) - (AVG(dpd) FILTER (WHERE {e}))", "POS mean SK_DPD last 3m minus months 4-12", False),
    ]
    a, ra = _run(con, view, cols, "w", "POS_CASH_balance")
    b, rb = _run(con, view, tcols, "trend", "POS_CASH_balance")
    return a.join(b), ra + rb


# ---------------------------------------------------------------- credit_card_balance
def agg_credit_card(con, path):
    view = f"""SELECT SK_ID_CURR, MONTHS_BALANCE AS m, GREATEST(AMT_BALANCE, 0) AS bal, AMT_CREDIT_LIMIT_ACTUAL AS lim,
        GREATEST(AMT_DRAWINGS_CURRENT, 0) AS draw, AMT_PAYMENT_TOTAL_CURRENT AS pay, AMT_INST_MIN_REGULARITY AS minreg, SK_DPD AS dpd
      FROM read_csv_auto('{path}') WHERE MONTHS_BALANCE <= 0"""
    cols = []
    for k in WIN_M:
        f = _win_cond("m", k, "months")
        p = f"w_cc_{k}m"
        cols += [
            (f"{p}_cnt", f"COUNT(*) FILTER (WHERE {f})", f"Credit-card monthly rows in last {k} months", True),
            (f"{p}_util", _div(f"SUM(bal) FILTER (WHERE {f} AND lim > 0)", f"SUM(lim) FILTER (WHERE {f} AND lim > 0)"),
             f"Sum balance / sum limit (limit>0 rows), last {k}m", False),
            (f"{p}_util_max", f"MAX(bal / NULLIF(lim, 0)) FILTER (WHERE {f})", f"Max monthly balance/limit, last {k}m", False),
            (f"{p}_dpd_cnt", f"COUNT(*) FILTER (WHERE {f} AND dpd > 0)", f"Card months with SK_DPD>0, last {k}m", True),
            (f"{p}_drawings_sum", f"SUM(draw) FILTER (WHERE {f})", f"Sum of current drawings, last {k}m", False),
            (f"{p}_pay_ratio", _div(f"SUM(pay) FILTER (WHERE {f} AND minreg > 0)", f"SUM(minreg) FILTER (WHERE {f} AND minreg > 0)"),
             f"Total payment / minimum instalment (minreg>0 rows), last {k}m", False),
        ]
    r, e = _recent_earlier("m", "months")
    rate = lambda c: _div(f"COUNT(*) FILTER (WHERE {c} AND dpd > 0)", f"COUNT(*) FILTER (WHERE {c})")
    util = lambda c: _div(f"SUM(bal) FILTER (WHERE {c} AND lim > 0)", f"SUM(lim) FILTER (WHERE {c} AND lim > 0)")
    tcols = [
        ("trend_cc_dpd_rate_diff", f"({rate(r)}) - ({rate(e)})", "Card dpd-month rate last 3m minus months 4-12", False),
        ("trend_cc_util_diff", f"({util(r)}) - ({util(e)})", "Card utilisation last 3m minus months 4-12", False),
    ]
    a, ra = _run(con, view, cols, "w", "credit_card_balance")
    b, rb = _run(con, view, tcols, "trend", "credit_card_balance")
    return a.join(b), ra + rb


# ---------------------------------------------------------------- previous_application: Approved vs Refused
def agg_prev_status(con, path):
    view = f"""SELECT SK_ID_CURR, NAME_CONTRACT_STATUS AS st, DAYS_DECISION AS dd, AMT_APPLICATION AS aa,
        AMT_CREDIT AS ac, AMT_ANNUITY AS an, CNT_PAYMENT AS cp
      FROM read_csv_auto('{path}') WHERE DAYS_DECISION <= 0"""
    cols = []
    for s, n in (("Approved", "approved"), ("Refused", "refused")):
        c = f"st = '{s}'"
        p = f"prevst_{n}"
        cols += [
            (f"{p}_cnt", f"COUNT(*) FILTER (WHERE {c})", f"Previous applications with status {s}", True),
            (f"{p}_share", _div(f"COUNT(*) FILTER (WHERE {c})", "COUNT(*)"), f"{s} share of all previous applications", False),
            (f"{p}_cnt_1y", f"COUNT(*) FILTER (WHERE {c} AND dd >= -365)", f"{s} previous applications decided in last 365 days", True),
            (f"{p}_amt_application_sum", f"SUM(aa) FILTER (WHERE {c})", f"Sum AMT_APPLICATION of {s} applications", False),
            (f"{p}_amt_application_mean", f"AVG(aa) FILTER (WHERE {c})", f"Mean AMT_APPLICATION of {s} applications", False),
            (f"{p}_amt_application_max", f"MAX(aa) FILTER (WHERE {c})", f"Max AMT_APPLICATION of {s} applications", False),
            (f"{p}_days_since_last", f"-MAX(dd) FILTER (WHERE {c})", f"Days since most recent {s} decision (recency)", False),
            (f"{p}_days_since_first", f"-MIN(dd) FILTER (WHERE {c})", f"Days since oldest {s} decision", False),
            (f"{p}_annuity_mean", f"AVG(an) FILTER (WHERE {c})", f"Mean AMT_ANNUITY of {s} applications", False),
            (f"{p}_cnt_payment_mean", f"AVG(cp) FILTER (WHERE {c})", f"Mean CNT_PAYMENT of {s} applications", False),
        ]
    ca = "st = 'Approved'"
    cols += [
        ("prevst_approved_amt_credit_sum", f"SUM(ac) FILTER (WHERE {ca})", "Sum AMT_CREDIT of Approved applications", False),
        ("prevst_approved_amt_credit_mean", f"AVG(ac) FILTER (WHERE {ca})", "Mean AMT_CREDIT of Approved applications", False),
        ("prevst_approved_credit_to_application", _div(f"SUM(ac) FILTER (WHERE {ca})", f"SUM(aa) FILTER (WHERE {ca})"),
         "Approved: sum credit granted / sum amount applied", False),
        ("prevst_refused_share_1y", _div("COUNT(*) FILTER (WHERE st = 'Refused' AND dd >= -365)", "COUNT(*) FILTER (WHERE dd >= -365)"),
         "Refused / all previous applications decided in last 365 days", False),
        ("prevst_last_decision_refused",
         "CASE WHEN COUNT(*) FILTER (WHERE st IN ('Approved','Refused')) = 0 THEN NULL "
         "ELSE CAST(ARG_MAX(st, dd) FILTER (WHERE st IN ('Approved','Refused')) = 'Refused' AS INTEGER) END",
         "1 if the most recent Approved/Refused decision was Refused", False),
    ]
    return _run(con, view, cols, "prevst", "previous_application")


# ---------------------------------------------------------------- bureau: Active vs Closed
def agg_bureau_ac(con, path):
    view = f"""SELECT SK_ID_CURR, CREDIT_ACTIVE AS st, DAYS_CREDIT AS dc, CREDIT_DAY_OVERDUE AS dov,
        AMT_CREDIT_SUM AS cs, AMT_CREDIT_SUM_DEBT AS debt, AMT_CREDIT_SUM_OVERDUE AS ov, AMT_CREDIT_MAX_OVERDUE AS mov,
        CNT_CREDIT_PROLONG AS pro, AMT_ANNUITY AS an, AMT_CREDIT_SUM_LIMIT AS lim
      FROM read_csv_auto('{path}') WHERE DAYS_CREDIT <= 0"""
    cols = []
    for s in ("Active", "Closed"):
        c = f"st = '{s}'"
        p = f"bureauac_{s.lower()}"
        cols += [
            (f"{p}_cnt", f"COUNT(*) FILTER (WHERE {c})", f"Bureau credits with CREDIT_ACTIVE={s}", True),
            (f"{p}_credit_sum", f"SUM(cs) FILTER (WHERE {c})", f"Sum AMT_CREDIT_SUM, {s} credits", False),
            (f"{p}_debt_sum", f"SUM(debt) FILTER (WHERE {c})", f"Sum AMT_CREDIT_SUM_DEBT, {s} credits", False),
            (f"{p}_util", _div(f"SUM(debt) FILTER (WHERE {c} AND cs > 0)", f"SUM(cs) FILTER (WHERE {c} AND cs > 0)"),
             f"Sum debt / sum credit (credit>0 rows), {s} credits", False),
            (f"{p}_overdue_sum", f"SUM(ov) FILTER (WHERE {c})", f"Sum AMT_CREDIT_SUM_OVERDUE, {s} credits", False),
            (f"{p}_overdue_cnt", f"COUNT(*) FILTER (WHERE {c} AND dov > 0)", f"{s} credits with CREDIT_DAY_OVERDUE>0", True),
            (f"{p}_day_overdue_max", f"MAX(dov) FILTER (WHERE {c})", f"Max CREDIT_DAY_OVERDUE, {s} credits", False),
            (f"{p}_max_overdue_amt_max", f"MAX(mov) FILTER (WHERE {c})", f"Max AMT_CREDIT_MAX_OVERDUE, {s} credits", False),
            (f"{p}_prolong_sum", f"SUM(pro) FILTER (WHERE {c})", f"Sum CNT_CREDIT_PROLONG, {s} credits", False),
            (f"{p}_annuity_sum", f"SUM(an) FILTER (WHERE {c})", f"Sum AMT_ANNUITY, {s} credits", False),
            (f"{p}_days_since_last", f"-MAX(dc) FILTER (WHERE {c})", f"Days since most recently opened {s} credit", False),
            (f"{p}_days_since_first", f"-MIN(dc) FILTER (WHERE {c})", f"Days since oldest opened {s} credit", False),
        ]
    cols.append(("bureauac_active_limit_sum", "SUM(lim) FILTER (WHERE st = 'Active')", "Sum AMT_CREDIT_SUM_LIMIT, Active credits", False))
    return _run(con, view, cols, "bureauac", "bureau")


AGGREGATORS = {
    "installments_payments": ("installments_payments.csv", agg_installments),
    "POS_CASH_balance": ("POS_CASH_balance.csv", agg_pos),
    "credit_card_balance": ("credit_card_balance.csv", agg_credit_card),
    "previous_application": ("previous_application.csv", agg_prev_status),
    "bureau": ("bureau.csv", agg_bureau_ac),
}
