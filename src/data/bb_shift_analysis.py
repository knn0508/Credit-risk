"""A2: cause of the bureau_balance coverage shift (train ~35% vs test ~100% among bureau holders). Diagnostic only, no target
used for selection (default rate is shown descriptively for train rows only). Output: data/interim/bb_shift_analysis.json
Usage: python -m src.data.bb_shift_analysis  (-> data/interim/bb_shift_analysis.json, bb_selection_analysis.json)
"""
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

RAW = Path("data/raw")


def main():
    con = duckdb.connect()
    con.execute("SET threads=2")
    con.execute("SET memory_limit='3GB'")
    q = lambda s: con.execute(s).fetchdf()
    out = {}
    con.execute(f"CREATE TABLE bureau AS SELECT * FROM read_csv_auto('{RAW / 'bureau.csv'}')")
    con.execute(f"CREATE TABLE bbid AS SELECT SK_ID_BUREAU, COUNT(*) n, MIN(MONTHS_BALANCE) mn, MAX(MONTHS_BALANCE) mx "
                f"FROM read_csv_auto('{RAW / 'bureau_balance.csv'}') GROUP BY 1")
    con.execute(f"CREATE TABLE app AS SELECT SK_ID_CURR, 'train' AS split, TARGET FROM read_csv_auto('{RAW / 'application_train.csv'}') "
                f"UNION ALL SELECT SK_ID_CURR, 'test', NULL FROM read_csv_auto('{RAW / 'application_test.csv'}')")
    con.execute("CREATE TABLE b AS SELECT bu.*, (bb.SK_ID_BUREAU IS NOT NULL)::INT AS has_bb, bb.n AS bb_n, bb.mn, bb.mx "
                "FROM bureau bu LEFT JOIN bbid bb USING (SK_ID_BUREAU)")
    out["bureau_rows"] = int(q("SELECT COUNT(*) c FROM bureau").c[0])
    out["bb_distinct_bureau_ids"] = int(q("SELECT COUNT(*) c FROM bbid").c[0])
    out["bb_ids_not_in_bureau"] = int(q("SELECT COUNT(*) c FROM bbid WHERE SK_ID_BUREAU NOT IN (SELECT SK_ID_BUREAU FROM bureau)").c[0])
    out["bureau_customers_not_in_application"] = int(q("SELECT COUNT(DISTINCT SK_ID_CURR) c FROM bureau WHERE SK_ID_CURR NOT IN (SELECT SK_ID_CURR FROM app)").c[0])

    # 1. credit-level coverage by split
    out["credit_level_by_split"] = q("""SELECT a.split, COUNT(*) credits, AVG(has_bb) bb_cov FROM b JOIN app a USING (SK_ID_CURR) GROUP BY 1""").to_dict("records")
    # 2. customer-level coverage: any / all / share of credits, by split
    cust = q("""SELECT a.split, SK_ID_CURR, COUNT(*) n_credits, SUM(has_bb) n_bb, MAX(has_bb) any_bb
                FROM b JOIN app a USING (SK_ID_CURR) GROUP BY 1, 2""")
    cust["share"] = cust.n_bb / cust.n_credits
    out["customer_level"] = {
        s: {"customers": int(len(g)), "any_bb": round(float(g.any_bb.mean()), 4), "all_credits_bb": round(float((g.n_bb == g.n_credits).mean()), 4),
            "mean_credit_share_with_bb": round(float(g.share.mean()), 4),
            "share_among_any_bb_customers_mean": round(float(g[g.any_bb == 1].share.mean()), 4)} for s, g in cust.groupby("split")}
    # all-or-nothing? distribution of share among customers with any bb and >=2 credits
    m = cust[(cust.n_credits >= 2) & (cust.any_bb == 1)]
    out["partial_vs_full_given_any_bb_n_ge2"] = {s: {"full": round(float((g.share == 1).mean()), 4), "partial": round(float(((g.share > 0) & (g.share < 1)).mean()), 4)} for s, g in m.groupby("split")}

    # 3. by credit attributes (credit-level, split)
    out["by_credit_active"] = q("""SELECT a.split, CREDIT_ACTIVE, COUNT(*) n, AVG(has_bb) bb_cov FROM b JOIN app a USING (SK_ID_CURR) GROUP BY 1,2 ORDER BY 1,2""").to_dict("records")
    out["by_days_credit_bucket"] = q("""SELECT a.split, CASE WHEN DAYS_CREDIT >= -365 THEN '0-1y' WHEN DAYS_CREDIT >= -730 THEN '1-2y'
         WHEN DAYS_CREDIT >= -1460 THEN '2-4y' ELSE '4y+' END bucket, COUNT(*) n, AVG(has_bb) bb_cov
         FROM b JOIN app a USING (SK_ID_CURR) GROUP BY 1,2 ORDER BY 1,2""").to_dict("records")
    out["by_credit_type_top"] = q("""SELECT a.split, CREDIT_TYPE, COUNT(*) n, AVG(has_bb) bb_cov FROM b JOIN app a USING (SK_ID_CURR)
         WHERE CREDIT_TYPE IN ('Consumer credit','Credit card','Car loan','Mortgage','Microloan') GROUP BY 1,2 ORDER BY 2,1""").to_dict("records")
    # 4. ID structure: coverage by SK_ID_BUREAU decile and by SK_ID_CURR decile
    out["by_sk_id_bureau_decile"] = q("""SELECT d, MIN(SK_ID_BUREAU) lo, MAX(SK_ID_BUREAU) hi, COUNT(*) n, AVG(has_bb) bb_cov FROM
         (SELECT *, NTILE(10) OVER (ORDER BY SK_ID_BUREAU) d FROM b) GROUP BY d ORDER BY d""").to_dict("records")
    out["by_sk_id_curr_decile_train"] = q("""SELECT d, MIN(SK_ID_CURR) lo, MAX(SK_ID_CURR) hi, COUNT(*) n, AVG(any_bb) cust_any_bb FROM
         (SELECT *, NTILE(10) OVER (ORDER BY SK_ID_CURR) d FROM (SELECT SK_ID_CURR, MAX(has_bb) any_bb FROM b WHERE SK_ID_CURR IN
           (SELECT SK_ID_CURR FROM app WHERE split='train') GROUP BY 1)) GROUP BY d ORDER BY d""").to_dict("records")
    # 5. split-level: are test customers a distinct SK_ID_CURR population? (ID ranges)
    out["sk_id_curr_ranges"] = q("SELECT split, MIN(SK_ID_CURR) lo, MAX(SK_ID_CURR) hi, COUNT(*) n FROM app GROUP BY 1").to_dict("records")
    # 6. distribution of bb months window
    out["bb_months_window"] = q("SELECT MIN(mn) min_m, MAX(mx) max_m, AVG(n) avg_rows_per_credit FROM bbid").to_dict("records")[0]
    out["credits_with_bb_vs_days_credit"] = q("""SELECT has_bb, AVG(DAYS_CREDIT) mean_days_credit, MIN(DAYS_CREDIT) mn, MAX(DAYS_CREDIT) mx FROM b GROUP BY 1""").to_dict("records")
    # 7. customers in train WITHOUT bb: do they look like test customers in other tables? (previous_application / installments presence)
    con.execute(f"CREATE TABLE prevc AS SELECT DISTINCT SK_ID_CURR FROM read_csv_auto('{RAW / 'previous_application.csv'}')")
    cust2 = cust.merge(q("SELECT SK_ID_CURR, 1 AS has_prev FROM prevc"), on="SK_ID_CURR", how="left").fillna({"has_prev": 0})
    out["prev_app_presence_by_split_and_bb"] = {f"{s}|any_bb={int(k)}": round(float(g.has_prev.mean()), 4) for (s, k), g in cust2.groupby(["split", "any_bb"])}
    # 8. default rate (train, descriptive)
    tgt = q("SELECT SK_ID_CURR, TARGET FROM app WHERE split='train'")
    cust3 = cust.merge(tgt, on="SK_ID_CURR")
    out["train_default_rate_by_any_bb"] = {int(k): {"n": int(len(g)), "default_rate": round(float(g.TARGET.mean()), 4)} for k, g in cust3.groupby("any_bb")}
    # within-customer-population control: restrict to customers with >=1 credit opened in last 4y (inside the bb window)
    # 8b. regime check: bureau.AMT_ANNUITY observability vs bureau_balance presence (credit level)
    out["annuity_vs_bb_by_split"] = q("""SELECT a.split, has_bb, COUNT(*) n, AVG((AMT_ANNUITY IS NULL)::INT) annuity_null,
         AVG((AMT_CREDIT_MAX_OVERDUE IS NULL)::INT) max_overdue_null, AVG((DAYS_ENDDATE_FACT IS NULL)::INT) enddate_fact_null,
         AVG((AMT_CREDIT_SUM_LIMIT IS NULL)::INT) limit_null, AVG(DAYS_CREDIT_UPDATE) mean_days_credit_update
         FROM b JOIN app a USING (SK_ID_CURR) GROUP BY 1,2 ORDER BY 1,2""").to_dict("records")
    out["train_p_bb_given_annuity_notnull"] = float(q("SELECT AVG(has_bb) p FROM b JOIN app a USING (SK_ID_CURR) WHERE a.split='train' AND AMT_ANNUITY IS NOT NULL").p[0])
    out["train_p_bb_given_annuity_null"] = float(q("SELECT AVG(has_bb) p FROM b JOIN app a USING (SK_ID_CURR) WHERE a.split='train' AND AMT_ANNUITY IS NULL").p[0])
    for s in ("train", "test"):
        out[f"{s}_customers_all_credits_annuity_null"] = q(f"SELECT AVG(all_null) p, COUNT(*) n FROM (SELECT MIN((AMT_ANNUITY IS NULL)::INT) all_null FROM b JOIN app a USING (SK_ID_CURR) WHERE a.split='{s}' GROUP BY SK_ID_CURR)").to_dict("records")[0]
    # 9. coverage per customer count of credits
    cust["nbucket"] = pd.cut(cust.n_credits, [0, 1, 3, 6, 1000], labels=["1", "2-3", "4-6", "7+"])
    out["customer_any_bb_by_n_credits"] = {f"{s}|{k}": round(float(g.any_bb.mean()), 4) for (s, k), g in cust.groupby(["split", "nbucket"], observed=True)}
    Path("data/interim").mkdir(parents=True, exist_ok=True)
    Path("data/interim/bb_shift_analysis.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, default=str))


def selection_analysis(threads=4):
    """Is bureau_balance presence (customer level, train) predictable from other columns? Does test resemble train(bb=1)?
    LightGBM CPU 3-fold; BB9 columns and the target are excluded from the features."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from src.data.adversarial import BB9, prep
    tr = pd.read_parquet("data/processed/application_train.parquet")
    te = pd.read_parquet("data/processed/application_test.parquet")
    tr = tr[tr.bureau_has_history == 1]
    te = te[te.bureau_has_history == 1]
    feats = [c for c in te.columns if c not in BB9 and c != "sk_id_curr"]
    prm = dict(n_estimators=150, learning_rate=0.1, num_leaves=31, min_child_samples=200, subsample=0.8, subsample_freq=1,
               colsample_bytree=0.5, random_state=42, deterministic=True, force_row_wise=True, verbose=-1, n_jobs=threads)

    def cv(X, y):
        s = []
        for a, b in StratifiedKFold(3, shuffle=True, random_state=42).split(X, y):
            m = lgb.LGBMClassifier(**prm).fit(X.iloc[a], y[a])
            s.append(roc_auc_score(y[b], m.predict_proba(X.iloc[b])[:, 1]))
        return round(float(np.mean(s)), 4)
    has = tr.bureau_months_count_sum.notna().to_numpy()
    out = {"train_bureau_holders": int(len(tr)), "train_bb_present": int(has.sum()), "test_bureau_holders": int(len(te))}
    out["auc_predict_bb_presence_in_train"] = cv(prep(tr[feats]), has.astype(int))
    ann = [c for c in feats if c.startswith("bureau_amt_annuity")]
    keep = [c for c in feats if c not in ann]
    out["annuity_columns_excluded_in_variant"] = ann
    out["auc_predict_bb_presence_in_train_without_annuity"] = cv(prep(tr[keep]), has.astype(int))
    out["adversarial_auc_all_train_vs_test_without_bb9_annuity"] = cv(
        prep(pd.concat([tr[keep], te[keep]], ignore_index=True)), np.r_[np.zeros(len(tr), int), np.ones(len(te), int)])
    for name, sub in (("train_bb1_vs_test", tr[has]), ("train_bb0_vs_test", tr[~has])):
        X = prep(pd.concat([sub[feats], te[feats]], ignore_index=True))
        y = np.r_[np.zeros(len(sub), int), np.ones(len(te), int)]
        out[f"adversarial_auc_{name}"] = cv(X, y)
    Path("data/interim/bb_selection_analysis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))



if __name__ == "__main__":
    main()
    selection_analysis()
