"""FINAL holdout report for v2 (DuckDB) bundles — D2, decisions/0005: holdout opened ONCE, everything frozen beforehand.
Usage: python -m src.evaluation.run_holdout_v2 artifacts/models/<version> reports/frozen_d2_<version>.json <baseline_holdout_json>
       [--dry-run-train N OUT_DIR]   # code check on N TRAIN rows (no holdout read), outputs to OUT_DIR
Features: src.evaluation.features_v2.load_features (same code path as training). Thresholds: primary + secondary from the frozen
file; calibrator: bundle calibrator.joblib (sha256 checked against the frozen file). Writes reports/holdout_<version>.json and
reports/subgroups_<version>_holdout.md. Baseline numbers are READ from its existing holdout report/subgroup file (not re-run).
Never logs individual applicants.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .cost import cost_sensitivity
from .features_v2 import load_features
from .metrics import bootstrap_auc_ci, calibration_metrics, discrimination, reliability_table
from .proxy_audit import disparity, group_importance, parse_audit_md, subgroup_delta
from .run_audit import COLS, to_md
from .run_phase_d_oof import tree_shap
from .subgroups import age_groups, audit
from .thresholds import band_stats, is_monotone

AUDIT_GROUPS = ["code_gender", "age_group", "name_education_type", "name_family_status", "occupation_type",
                "organization_type", "region_rating_client", "children_group"]
D4_GROUPS = ["age_group", "code_gender", "region_rating_client", "name_education_type", "occupation_type", "name_family_status"]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(bundle: str, frozen: str, base_json: str, dry_n: int | None = None, out_dir: str = "reports") -> dict:
    b, out = Path(bundle), Path(out_dir)
    fz = json.loads(Path(frozen).read_text())
    assert fz["model_version"] == b.name
    assert sha256(b / "calibrator.joblib") == fz["calibrator"]["sha256"], "calibrator changed after freeze"
    assert sha256(b / "model.joblib") == fz["model_sha256"], "model changed after freeze"
    lo, hi = fz["primary_thresholds"]["low_max"], fz["primary_thresholds"]["medium_max"]
    lo2, hi2 = fz["secondary_thresholds"]["low_max"], fz["secondary_thresholds"]["medium_max"]
    model, cal = joblib.load(b / "model.joblib"), joblib.load(b / "calibrator.joblib")
    if dry_n:
        X, y, ids = load_features(b, "train")
        X, y, ids = X.iloc[:dry_n], y.iloc[:dry_n], ids.iloc[:dry_n]
        source = f"DRY RUN on {dry_n} train rows (not holdout)"
    else:
        X, y, ids = load_features(b, "holdout")
        source = "holdout (role='holdout', v_holdout) — opened once (decisions/0005)"
    yy = y.to_numpy()
    p_raw = model.predict_proba(X)[:, 1]
    p = cal.predict(p_raw)
    prim, sec = band_stats(yy, p, lo, hi), band_stats(yy, p, lo2, hi2)
    res = {"model_version": b.name, "source": source, "n_holdout": len(yy), "base_rate": float(yy.mean()),
           "thresholds_frozen_from_oof": {"low_max": lo, "medium_max": hi, "frozen_file": str(frozen)},
           "calibrator_sha256": fz["calibrator"]["sha256"],
           "discrimination_raw": discrimination(yy, p_raw), "discrimination_cal": discrimination(yy, p),
           "auc_ci95": bootstrap_auc_ci(yy, p), "calibration_raw": calibration_metrics(yy, p_raw),
           "calibration_cal": calibration_metrics(yy, p), "reliability_raw": reliability_table(yy, p_raw),
           "reliability_cal": reliability_table(yy, p),
           "bands": prim["bands"], "high": prim["confusion_high"], "bands_monotone": is_monotone(prim),
           "secondary_thresholds": {**sec, "monotone": is_monotone(sec)},
           "cost_sensitivity_ASSUMPTION": cost_sensitivity(yy, p)}
    res["checks"] = {"ece_cal_le_0.005": res["calibration_cal"]["ece"] <= 0.005, "bands_monotone_primary": res["bands_monotone"],
                     "bands_monotone_secondary": res["secondary_thresholds"]["monotone"]}
    # subgroup audit (frozen primary thresholds)
    d = pd.read_parquet("data/processed/application_train.parquet", columns=["sk_id_curr", *COLS])
    df = pd.DataFrame({"sk_id_curr": ids.to_numpy(), "target": yy, "p_cal": p, "p_raw": p_raw})
    n0 = len(df)
    df = df.merge(d, on="sk_id_curr", how="left", validate="1:1")
    assert len(df) == n0, "row count changed in join"
    df["age_group"] = age_groups(df.days_birth)
    df["children_group"] = df.cnt_children.clip(upper=3).astype("Int64").astype(str).replace("3", "3+")
    base_md = Path(base_json).with_name(Path(base_json).name.replace("holdout_", "subgroups_").replace(".json", "_holdout.md"))
    old = parse_audit_md(base_md.read_text(encoding="utf-8"))
    parts = [f"# Subgroup audit — {b.name} ({source}; hədlər OOF-dan dondurulub: low_max={lo}, medium_max={hi})\n",
             "Statistik audit, ədalətlilik sübutu deyil. Kiçik qruplar (n<100 və ya <10 müsbət): AUC 'insufficient'.\n"]
    tables, res["subgroups"] = {}, {}
    for g in AUDIT_GROUPS:
        tables[g] = audit(df, g, lo, hi)
        parts.append(f"\n## {g}\n\n" + tables[g].round(4).pipe(to_md) + "\n")
    parts.append(f"\n\n# Baseline müqayisəsi (holdout): {b.name} vs {base_md.name} (baseline faylı oxunub, yenidən işlədilməyib)\n"
                 "d_* = namizəd − baseline; hər model öz dondurulmuş hədləri ilə. Disparity = n≥1000 qruplar üzrə yayılma.\n")
    for g in D4_GROUPS:
        t = tables[g]
        big = t[t.n >= 1000]
        entry = {"disparity_new": disparity(t), "max_abs_calib_gap_n_ge_1000": float(big.calib_gap.abs().max())}
        if g in old:
            dd = subgroup_delta(t, old[g])
            entry["disparity_old"] = disparity(old[g])
            cols = ["group", "n_new", "default_rate_new", "mean_p_cal_new", "calib_gap_new", "calib_gap_old", "high_share_new",
                    "high_share_old", "d_high_share", "auc_new", "auc_old", "d_auc"]
            parts.append(f"\n## {g}\n\n" + to_md(dd[cols].round(4)) +
                         f"\n\nDisparity new {entry['disparity_new']} | old {entry['disparity_old']}\n")
        res["subgroups"][g] = entry
    (out / f"subgroups_{b.name}_holdout.md").write_text("\n".join(parts), encoding="utf-8")
    # SHAP (CPU, 5000-row sample)
    S = X.sample(min(5000, len(X)), random_state=42)
    sv, base = tree_shap(model, S)
    imp = sv.abs().mean().sort_values(ascending=False)
    res["shap_method"] = "shap_tree (xgboost pred_contribs = TreeSHAP, CPU), log-odds raw model"
    res["shap_top25_mean_abs_log_odds"] = {k: float(v) for k, v in imp.head(25).items()}
    res["shap_groups"] = group_importance(imp).reset_index(names="group").to_dict("records")
    # baseline side-by-side (read only)
    bj = json.loads(Path(base_json).read_text())
    res["baseline_holdout"] = {"model_version": bj["model_version"], "file": str(base_json),
                               **{k: bj[k] for k in ("discrimination_cal", "auc_ci95", "calibration_cal", "bands", "high",
                                                    "thresholds_frozen_from_oof")}}
    (out / f"holdout_{b.name}.json").write_text(json.dumps(res, indent=2, default=str))
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    dry = a.index("--dry-run-train") if "--dry-run-train" in a else None
    if dry is not None:
        r = main(a[0], a[1], a[2], int(a[dry + 1]), a[dry + 2])
    else:
        r = main(a[0], a[1], a[2])
    print(r["source"], r["n_holdout"])
    print(json.dumps({k: r[k] for k in ("discrimination_cal", "auc_ci95", "calibration_raw", "calibration_cal", "bands", "high",
                                         "checks")}, indent=1))
    print(json.dumps({k: v for k, v in r["secondary_thresholds"].items() if k != "confusion_high"}, indent=1))
    print(json.dumps(r["subgroups"], indent=1))
    print(list(r["shap_top25_mean_abs_log_odds"].items())[:12])
