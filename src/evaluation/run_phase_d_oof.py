"""Phase D (holdout-free) runner: SHAP on TRAIN rows, v2 group importance, proxy check, OOF subgroup deltas vs baseline.
Usage: python -m src.evaluation.run_phase_d_oof <candidate_bundle> <low_max> <medium_max> <baseline_bundle> <base_low> <base_med>
Requires <candidate_bundle>/calibrator.joblib (run_oof first). Loads ONLY role='train' rows (db.load_split('train'));
holdout rows / application_test are never read. Writes reports/shap_proxy_<version>.json and
reports/subgroups_<version>_oof.md (run_audit output + baseline comparison + proxy sections).
SHAP = model behaviour (log-odds of raw model), not causality. Audit is statistical, not proof of fairness.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import run_audit
from .proxy_audit import V2_GROUPS, disparity, feature_group, group_importance, proxy_correlations, subgroup_delta
from .subgroups import age_groups, audit

SEED, N_SHAP, N_PROXY = 42, 5000, 50000
GROUPS = ["age_group", "code_gender", "region_rating_client", "name_education_type", "occupation_type", "name_family_status"]


def load_train_features(bundle: Path):
    """Feature matrix for role='train' rows in bundle feature order (same code path as src.models.data_source.load_train_db,
    without its protocol assertion, which reads target of all rows)."""
    from src.data import db
    from src.models import protocol
    from src.models.data_source import V2_PREFIXES, finish
    from src.models.train_baseline import xy_from_df
    cfg = protocol.load_config()
    names = json.loads((bundle / "feature_names.json").read_text())
    raw = db.load_split("train")
    raw.columns = [c.lower() for c in raw.columns]
    raw.pop("fold")
    v2_all = [c for c in raw.columns if c.startswith(V2_PREFIXES)]
    X, y, ids = xy_from_df(raw.drop(columns=v2_all), cfg)
    X = pd.concat([X, raw[[c for c in v2_all if c in names]]], axis=1)
    X = finish(X, cfg.get("feature_groups"), list(cfg.get("drop_features") or []))
    miss = [c for c in names if c not in X.columns]
    assert not miss, f"missing features: {miss[:5]}"
    hold = set(json.loads((bundle / "split.json").read_text())["holdout_ids"])
    assert not set(ids) & hold, "train rows overlap holdout ids"
    return X[names].reset_index(drop=True), y.reset_index(drop=True), ids.reset_index(drop=True)


def tree_shap(model, X: pd.DataFrame) -> pd.DataFrame:
    """Exact TreeSHAP (tree_path_dependent, log-odds) via XGBoost pred_contribs on CPU; columns = input features."""
    import xgboost as xgb
    pre, clf = model.named_steps["pre"], model.named_steps["clf"]
    Xt = pre.transform(X)
    out = list(pre.get_feature_names_out())
    bst = clf.get_booster()
    bst.set_param({"device": "cpu"})
    dm = xgb.DMatrix(np.asarray(Xt, dtype=float), feature_names=bst.feature_names, missing=np.nan)
    c = bst.predict(dm, pred_contribs=True)
    return pd.DataFrame(c[:, :-1], columns=out, index=X.index)[list(X.columns)], float(c[0, -1])


def main(bundle, low_max, med_max, base_bundle, base_low, base_med):
    b, bb = Path(bundle), Path(base_bundle)
    model = joblib.load(b / "model.joblib")
    X, y, ids = load_train_features(b)
    oof = pd.read_parquet(b / "oof_predictions.parquet")
    assert (oof.sk_id_curr.to_numpy() == ids.to_numpy()).all(), "OOF order != train rows"
    res = {"model_version": b.name, "data": "role='train' rows only (holdout not opened)", "n_train": len(X)}

    # --- SHAP (train sample; model saw these rows in its final fit -> in-sample behaviour) ---
    S = X.sample(N_SHAP, random_state=SEED)
    sv, base = tree_shap(model, S)
    margin = model.named_steps["clf"].predict(model.named_steps["pre"].transform(S), output_margin=True)
    res["shap_additivity_max_abs_err"] = float(np.max(np.abs(sv.sum(axis=1).to_numpy() + base - margin)))
    from src.explainability.shap_explainer import ShapExplainer, load_display_names
    try:  # cross-check against the serving explainer (shap.TreeExplainer)
        ex = ShapExplainer(model, pd.read_parquet(b / "background.parquet")[list(X.columns)], max_background=50)
        chk = ex.shap_values(S.iloc[:20])
        res["shap_vs_ShapExplainer_max_abs_diff_20rows"] = float((chk - sv.iloc[:20]).abs().to_numpy().max())
    except Exception as e:  # noqa: BLE001 - recorded in report, not hidden
        res["shap_vs_ShapExplainer_max_abs_diff_20rows"] = f"ERROR: {type(e).__name__}: {str(e)[:200]}"
    imp = sv.abs().mean().sort_values(ascending=False)
    disp = load_display_names()
    res["shap"] = {"n_rows": N_SHAP, "seed": SEED, "space": "log_odds_raw", "base_value": base,
                   "top30": [{"rank": i + 1, "feature": f, "display_name": disp.get(f, f), "mean_abs_shap": float(v),
                              "group": feature_group(f)}
                             for i, (f, v) in enumerate(imp.head(30).items())],
                   "top1_share": float(imp.iloc[0] / imp.sum()),
                   "groups": group_importance(imp).reset_index(names="group").to_dict("records"),
                   "v2_top10": [{"feature": f, "mean_abs_shap": float(v), "rank": int(list(imp.index).index(f)) + 1}
                                for f, v in imp[[c for c in imp.index if c.startswith(V2_GROUPS)]].head(10).items()]}
    prevst = [c for c in X.columns if c.startswith("prevst_")]
    res["coverage_train"] = {g: float(X[[c for c in X.columns if c.startswith(g)]].notna().any(axis=1).mean()) for g in V2_GROUPS}
    res["prevst_all_null_share_train"] = float(X[prevst].isna().all(axis=1).mean())

    # --- protected attributes (audit only), joined by id with row-count check ---
    attrs = pd.read_parquet("data/processed/application_train.parquet", columns=["sk_id_curr", "code_gender", "days_birth",
                                                                                  "region_rating_client"])
    A = pd.DataFrame({"sk_id_curr": ids}).merge(attrs, on="sk_id_curr", how="left", validate="1:1")
    assert len(A) == len(ids) and A.sk_id_curr.equals(ids)
    age = -A.days_birth / 365.25
    male = A.code_gender.map({"M": 1.0, "F": 0.0})
    P = X.sample(N_PROXY, random_state=SEED).index
    v2 = [c for c in X.columns if c.startswith(V2_GROUPS)]
    other = [c for c in X.columns if c not in v2 and c != "days_birth"]
    num = X.select_dtypes("number").columns
    prox = {}
    for nm, a in (("age_years", age), ("is_male", male), ("region_rating_client", A.region_rating_client)):
        prox[nm] = {"v2_top10": proxy_correlations(X.loc[P, v2], a.loc[P]).to_dict("records"),
                    "all_top10_excl_days_birth": proxy_correlations(X.loc[P, [c for c in num if c in other]], a.loc[P]).to_dict("records")}
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.model_selection import cross_val_score
    Xt = pd.DataFrame(np.asarray(model.named_steps["pre"].transform(X.loc[P]), float),
                      columns=model.named_steps["pre"].get_feature_names_out())
    mk = male.loc[P].notna().to_numpy()
    mv = {}
    for blk, cols in (("v2_only", v2), ("non_v2_excl_days_birth", other)):
        mv[blk] = {"is_male_cv_auc": float(cross_val_score(HistGradientBoostingClassifier(random_state=SEED), Xt.loc[mk, cols],
                                                            male.loc[P].to_numpy()[mk], cv=3, scoring="roc_auc").mean()),
                   "age_cv_r2": float(cross_val_score(HistGradientBoostingRegressor(random_state=SEED), Xt[cols],
                                                      age.loc[P].to_numpy(), cv=3, scoring="r2").mean())}
    res["proxy"] = {"n_sample": N_PROXY, "spearman": prox, "multivariate_3fold": mv}

    # --- OOF subgroup audit + baseline comparison ---
    md_path = run_audit.main(str(b), low_max, med_max, "oof")
    dn, do = run_audit.build_frame(b), run_audit.build_frame(bb)
    assert set(dn.sk_id_curr) == set(do.sk_id_curr), "candidate/baseline OOF ids differ"
    res["subgroups"] = {}
    parts = [f"\n\n# Baseline müqayisəsi (OOF): {b.name} vs {bb.name}\n",
             f"Hər model öz hədləri ilə: namizəd low_max={low_max}, medium_max={med_max}; baseline low_max={base_low}, "
             f"medium_max={base_med}. d_* = namizəd − baseline. Disparity = n≥1000 qruplar üzrə yayılma.\n"]
    for g in GROUPS:
        tn, to = audit(dn, g, low_max, med_max), audit(do, g, base_low, base_med)
        d = subgroup_delta(tn, to)
        res["subgroups"][g] = {"disparity_new": disparity(tn), "disparity_old": disparity(to),
                               "max_abs_d_high_share": float(d.d_high_share.abs().max()),
                               "max_abs_d_calib_gap": float(d.d_calib_gap.abs().max())}
        cols = ["group", "n_new", "default_rate_new", "mean_p_cal_new", "mean_p_cal_old", "calib_gap_new", "calib_gap_old",
                "high_share_new", "high_share_old", "d_high_share", "auc_new", "auc_old", "d_auc"]
        parts.append(f"\n## {g}\n\n" + run_audit.to_md(d[cols].round(4)) +
                     f"\n\nDisparity new {disparity(tn)} | old {disparity(to)}\n")
    parts.append("\n# Proxy yoxlaması (v2 feature-ları yaş/cins/region proksisidirmi?) — train, 50 000 nümunə\n")
    for nm, v in prox.items():
        parts.append(f"\n## {nm}: v2 top-5 |Spearman|\n\n" + run_audit.to_md(pd.DataFrame(v["v2_top10"]).head(5).round(4)) +
                     "\n\nMüqayisə — bütün non-v2 (days_birth xaric) top-5:\n\n" +
                     run_audit.to_md(pd.DataFrame(v["all_top10_excl_days_birth"]).head(5).round(4)) + "\n")
    parts.append("\n## Multivariat (HistGB, 3-fold CV)\n\n" + run_audit.to_md(pd.DataFrame(mv).T.reset_index(names="block").round(4)) + "\n")
    with open(md_path, "a", encoding="utf-8") as f:
        f.write("\n".join(parts))
    out = Path("reports") / f"shap_proxy_{b.name}.json"
    out.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    r = main(a[0], float(a[1]), float(a[2]), a[3], float(a[4]), float(a[5]))
    print(json.dumps({k: r[k] for k in ("shap_additivity_max_abs_err", "shap_vs_ShapExplainer_max_abs_diff_20rows", "coverage_train",
                                        "prevst_all_null_share_train")}, indent=1))
    print(json.dumps(r["shap"]["groups"], indent=1))
    print([(t["feature"], round(t["mean_abs_shap"], 4)) for t in r["shap"]["top30"]])
    print(json.dumps(r["proxy"]["multivariate_3fold"], indent=1))
    print(json.dumps(r["subgroups"], indent=1))
