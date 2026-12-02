"""A3: adversarial validation train vs test (label = is_test). CPU LightGBM, 5-fold stratified, limited threads.

DIAGNOSTIC ONLY: TARGET is not read as a feature or label, and nothing here derives sample weights, row selection or model/threshold choice.
Usage: python -m src.data.adversarial [--data data/processed_v2] [--threads 4]  -> data/interim/adversarial.json
"""
import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

BB9 = ["bureau_has_bb_sum", "bureau_months_count_sum", "bureau_months_count_max", "bureau_months_oldest_max", "bureau_dpd_months_sum",
       "bureau_dpd_months_max", "bureau_dpd_severe_months_sum", "bureau_dpd_share_mean", "bureau_dpd_share_max"]
PARAMS = dict(objective="binary", n_estimators=150, learning_rate=0.1, num_leaves=31, min_child_samples=200, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, random_state=42, deterministic=True, force_row_wise=True, verbose=-1)


def prep(X):
    X = X.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("category")
        elif X[c].dtype == "float64":
            X[c] = X[c].astype("float32")
    return X


def cv_auc(X, y, threads, seed=42):
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    aucs = []
    for tr, va in skf.split(X, y):
        m = lgb.LGBMClassifier(**PARAMS, n_jobs=threads)
        m.fit(X.iloc[tr], y[tr])
        aucs.append(roc_auc_score(y[va], m.predict_proba(X.iloc[va])[:, 1]))
    return aucs


def univariate_auc(x, y):
    """AUC of a single feature for is_test (NaN mapped below the minimum -> missingness is itself a signal)."""
    if str(x.dtype) == "category":
        x = x.cat.codes.astype("float64").replace(-1, np.nan)
    x = x.astype("float64")
    v = x.fillna(x.min() - 1 if x.notna().any() else 0).to_numpy()
    a = roc_auc_score(y, v)
    return max(a, 1 - a)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed_v2")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    t0 = time.time()
    d = Path(a.data)
    tr, te = pd.read_parquet(d / "application_train.parquet"), pd.read_parquet(d / "application_test.parquet")
    new = json.loads((d / "new_columns.json").read_text())
    new_cols = [c for g in new.values() for c in g]
    feats = [c for c in te.columns if c != "sk_id_curr"]
    X = prep(pd.concat([tr[feats], te[feats]], ignore_index=True))
    y = np.r_[np.zeros(len(tr), int), np.ones(len(te), int)]
    out = {"rows": {"train": len(tr), "test": len(te)}, "n_features": len(feats), "params": PARAMS, "threads": a.threads}
    base_cols = [c for c in feats if c not in new_cols]
    ANN = [c for c in feats if c.startswith("bureau_amt_annuity") or (c.startswith("bureauac_") and "annuity" in c)]
    out["annuity_columns"] = ANN
    sets = {"all": feats, "no_bureau_balance9": [c for c in feats if c not in BB9],
            "base_only": base_cols, "new_only": new_cols,
            "no_bb9_no_new": [c for c in base_cols if c not in BB9],
            "no_bb9_no_annuity": [c for c in feats if c not in BB9 and c not in ANN],
            "no_bb9_no_annuity_no_new": [c for c in base_cols if c not in BB9 and c not in ANN]}
    out["cv_auc"] = {}
    for k, cols in sets.items():
        s = cv_auc(X[cols], y, a.threads)
        out["cv_auc"][k] = {"n_features": len(cols), "folds": [round(v, 4) for v in s], "mean": round(float(np.mean(s)), 4), "std": round(float(np.std(s)), 4)}
        print(k, out["cv_auc"][k], round(time.time() - t0), "s", flush=True)
    # importance (gain) from a full fit on all features; univariate AUC per feature
    m = lgb.LGBMClassifier(**PARAMS, n_jobs=a.threads, importance_type="gain").fit(X[feats], y)
    imp = pd.Series(m.feature_importances_, index=feats)
    imp = (imp / imp.sum()).sort_values(ascending=False)
    uni = {c: univariate_auc(X[c], y) for c in feats}
    newset = set(new_cols)
    group_of = {c: g for g, cs in new.items() for c in cs}
    out["top_gain_importance"] = [{"column": c, "gain_share": round(float(v), 4), "univariate_auc": round(uni[c], 4),
                                   "new_v2_group": group_of.get(c)} for c, v in imp.head(30).items()]
    out["top_univariate_auc"] = [{"column": c, "univariate_auc": round(v, 4), "new_v2_group": group_of.get(c)}
                                 for c, v in sorted(uni.items(), key=lambda kv: -kv[1])[:30]]
    out["new_columns"] = sorted(({"column": c, "group": group_of[c], "univariate_auc": round(uni[c], 4), "gain_share": round(float(imp[c]), 5)}
                                 for c in new_cols), key=lambda r: -r["univariate_auc"])
    out["new_group_summary"] = {g: {"n": len(cs), "max_univariate_auc": round(max(uni[c] for c in cs), 4),
                                    "mean_univariate_auc": round(float(np.mean([uni[c] for c in cs])), 4),
                                    "gain_share_total": round(float(imp[cs].sum()), 4)} for g, cs in new.items()}
    out["new_total_gain_share"] = round(float(imp[new_cols].sum()), 4)
    out["runtime_seconds"] = round(time.time() - t0, 1)
    Path("data/interim").mkdir(parents=True, exist_ok=True)
    Path("data/interim/adversarial.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("done", out["runtime_seconds"], "s")


if __name__ == "__main__":
    main()
