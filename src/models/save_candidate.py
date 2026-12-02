"""Phase C2: qalib namizəd (tək tuned XGB, B2 trial41) bundle-ı. Donmuş 354-feature set (DB, yalnız train rows), GPU-da fit,
sonra booster CPU-ya keçirilir və CPU-da yüklə+proqnoz yoxlanılır. validation_status=unvalidated, calibrator yox (05-in işi).
OOF = C1 xgb_tuned seed 42 OOF (sabit iterasiya, eyni protokol). Holdout / application_test istifadə olunmur.
  python -m src.models.save_candidate --c1-tag c1-20261202"""
import argparse
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from . import benchmark, bundle, data_source, protocol
from .ablate import gpu_lock
from .ensemble_c1 import COMPONENTS, PREFIXES

ALGO_TAG = "xgb-frozenv2"


def gpu_name() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--c1-tag", required=True)
    ap.add_argument("--config", default=protocol.DEFAULT_CONFIG)
    a = ap.parse_args(argv)
    if benchmark.resolve_device("auto") != "cuda":
        raise SystemExit("BLOCKER: GPU yoxdur")
    cfg = protocol.load_config(a.config)
    seed = cfg["random_seed"]
    from src.data import db
    import duckdb
    con = duckdb.connect(db.DEFAULT_DB, read_only=True)
    meta_db = {k: json.loads(v) for k, v in con.execute("SELECT key, value FROM meta").fetchall()}
    all_cols = [r[0] for r in con.execute("DESCRIBE application_train").fetchall()]
    con.close()
    X, y, ids, fold, split = data_source.load_train_db(cfg, PREFIXES)
    assert X.shape[1] == 354
    oof = pd.read_parquet(Path("artifacts/ensemble_c1") / a.c1_tag / "xgb_tuned_seed42.parquet")
    assert (oof.sk_id_curr.to_numpy() == ids.to_numpy()).all() and (oof.fold.to_numpy() == fold).all()
    params = COMPONENTS["xgb_tuned"][2]
    with gpu_lock():
        model = benchmark.make("xgb", X, seed, params, "cuda").fit(X, y)
    dev = json.loads(model[-1].get_booster().save_config())["learner"]["generic_param"]["device"]
    assert str(dev).startswith("cuda"), dev
    sample = X.sample(2000, random_state=seed)
    p_gpu = model.predict_proba(sample)[:, 1]
    model[-1].get_booster().set_param({"device": "cpu"})
    model[-1].set_params(device="cpu")
    pref = tuple(cfg["excluded_drift_prefixes"])
    drift_excl = sorted(c.lower() for c in all_cols if c.lower().startswith(pref))
    from sklearn.metrics import average_precision_score, roc_auc_score
    metrics = {"roc_auc": float(roc_auc_score(oof.target, oof.p_raw)), "pr_auc": float(average_precision_score(oof.target, oof.p_raw))}
    d = bundle.save_bundle(cfg["models_dir"], model, list(X.columns), oof[["sk_id_curr", "fold", "p_raw", "target"]], split,
                           algorithm=ALGO_TAG, seed=seed, config_path="configs/training_frozen_v2_proposal.yaml",
                           data_version=meta_db["data_version"], metrics=metrics, positive_rate=float(y.mean()), X_train=X,
                           excluded_protected_features=cfg["excluded_protected_features"], excluded_drift_features=drift_excl,
                           device="cuda")
    m = json.loads((d / "metadata.json").read_text())
    import xgboost
    res = json.loads((Path("artifacts/ensemble_c1") / a.c1_tag / "results.json").read_text())
    m.update({
        "excluded_drift_decision": "decisions/0003 + decisions/0007",
        "train_device": "cuda", "inference_device": "cpu", "gpu_name": gpu_name(), "python_version": platform.python_version(),
        "model_params": params, "seeds": {"split_cv": seed, "model": seed, "oof_seeds_measured": [42, 1, 2, 3, 4]},
        "oof_seed_avg": {k: res["per_component"]["xgb_tuned"][k] for k in ("auc_mean", "auc_std", "pr_mean", "pr_std")},
        "feature_selection": {"source": "data/credit.duckdb (processed_v2)", "include_prefixes": PREFIXES, "feature_groups": [],
                              "drop_features": [], "n_features": X.shape[1]},
        "v2_columns": [c for c in X.columns if c.startswith(tuple(PREFIXES))],
        "serving_note": "v2 columns (w_/trend_/prevst_/bureauac_) are raw aggregates from processed_v2 (src/data/aggregate_v2.py); "
                        "serving must provide them per SK_ID_CURR; ft_ columns via src.features (add_ft)",
        "tuning": "Optuna xgb-b2-frozen-v2 trial41, n_estimators = mean ES best_iter x1.1",
        "xgboost_version": xgboost.__version__})
    (d / "metadata.json").write_text(json.dumps(m, indent=2, default=str))
    # CPU yoxlaması: yüklə, cpu-da proqnoz
    mdl, names, meta = bundle.load_bundle(d)
    b = mdl[-1].get_booster()
    assert json.loads(b.save_config())["learner"]["generic_param"]["device"] == "cpu"
    p_cpu = mdl.predict_proba(sample[names])[:, 1]
    diff = float(np.max(np.abs(p_cpu - p_gpu)))
    print(f"bundle {d}; cpu predict ok, max|cpu-gpu|={diff:.2e}; metrics {metrics}", flush=True)
    assert diff < 1e-4, diff
    m["cpu_check"] = {"rows": len(sample), "max_abs_diff_vs_gpu": diff}
    (d / "metadata.json").write_text(json.dumps(m, indent=2, default=str))
    print("done ->", d, flush=True)


if __name__ == "__main__":
    main()
