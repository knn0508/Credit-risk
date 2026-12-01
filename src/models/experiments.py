"""Phase A kiçik təcrübələr (A5 imbalance, A6 monotonic) — baseline params, sabit n_estimators, 5-fold CV yalnız train hissəsində.
Holdout / application_test istifadə olunmur. Saxlama (--save) yoxdur; yalnız artifacts/optuna/experiments_<exp>.json.
  python -m src.models.experiments --exp imbalance --device cuda
  python -m src.models.experiments --exp monotone --device cuda
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import brier_score_loss

from . import benchmark, protocol
from .tune_optuna import GpuMonitor, cv_eval, ece, load_train_part, prepare_folds

EXT_BASE = ["ext_source_1", "ext_source_2", "ext_source_3"]
EXT_FT = ["ft_ext_source_mean", "ft_ext_source_min", "ft_ext_source_prod"]  # ft_ext_source_missing_cnt: say, qeyri-monoton


def baseline_params(cfg: dict) -> dict:
    return {"subsample": 0.8, **cfg["model_params"]["xgb"]}  # benchmark.make default-ları ilə eyni


def verify_signs(Xt: pd.DataFrame, yt, cols: list[str]) -> dict:
    """Train-də Spearman(feature, target) və decil default rate; azalan asılılıq → mənfi korrelyasiya."""
    out = {}
    for c in cols:
        s = Xt[c]
        ok = s.notna()
        rho = float(spearmanr(s[ok], yt[ok])[0])
        q = pd.qcut(s[ok].rank(method="first"), 10, labels=False)
        rates = yt[ok].groupby(q).mean().round(4).tolist()
        out[c] = {"spearman": round(rho, 4), "decile_default_rate": rates,
                  "decile_monotone_decreasing": bool(np.all(np.diff(rates) <= 0.002))}
    return out


def run(name, folds, yt, params, device, extra=None):
    t0 = time.time()
    with GpuMonitor() as mon:
        oof, m, pf, _, devs = cv_eval(folds, yt, params, device, 42, early_stopping=False, extra=extra)
    if devs != {device}:
        raise RuntimeError(f"INVALID run {name}: booster device {devs}")
    r = {"name": name, "device": sorted(devs)[0], "roc_auc": round(m["roc_auc"], 4), "pr_auc": round(m["pr_auc"], 4),
         "fold_std": round(float(np.std([x["roc_auc"] for x in pf], ddof=1)), 4),
         "brier": round(float(brier_score_loss(yt, oof)), 4), "ece": round(ece(yt, oof), 4),
         "seconds": round(time.time() - t0), "gpu": mon.summary()}
    print(r, flush=True)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["imbalance", "monotone"], required=True)
    ap.add_argument("--device", choices=["cuda", "cpu"], required=True)
    ap.add_argument("--config", default=protocol.DEFAULT_CONFIG)
    ap.add_argument("--drop", nargs="*", default=[])
    a = ap.parse_args(argv)
    if a.device == "cuda" and benchmark.resolve_device("auto") != "cuda":
        raise SystemExit("BLOCKER: GPU yoxdur (səssiz CPU fallback qadağandır)")
    cfg, Xt, yt = load_train_part(a.config, a.drop)
    folds = prepare_folds(Xt, yt, cfg["random_seed"], cfg["cv_folds"])
    p0 = baseline_params(cfg)
    res = {"exp": a.exp, "config": a.config, "params": p0, "runs": []}
    if a.exp == "imbalance":
        spw = float((yt == 0).sum() / (yt == 1).sum())
        res["spw_full"] = spw
        for nm, extra in [("none", {}), ("spw_sqrt", {"scale_pos_weight": spw ** 0.5}), ("spw_full", {"scale_pos_weight": spw})]:
            res["runs"].append(run(nm, folds, yt, p0, a.device, extra))
    else:
        cand = [c for c in EXT_BASE + EXT_FT if c in Xt.columns]
        res["sign_check"] = verify_signs(Xt, yt, cand)
        print(json.dumps(res["sign_check"], indent=1), flush=True)
        bad = [c for c, v in res["sign_check"].items() if v["spearman"] >= 0]
        if bad:
            raise SystemExit(f"BLOCKER: işarə azalan deyil: {bad}")
        res["runs"].append(run("control_none", folds, yt, p0, a.device))
        base = [c for c in EXT_BASE if c in Xt.columns]
        res["runs"].append(run("mono_ext_source", folds, yt, p0, a.device, {"monotone_constraints": {c: -1 for c in base}}))
        res["runs"].append(run("mono_ext_source+ft", folds, yt, p0, a.device, {"monotone_constraints": {c: -1 for c in cand}}))
    Path("artifacts/optuna").mkdir(parents=True, exist_ok=True)
    Path(f"artifacts/optuna/experiments_{a.exp}.json").write_text(json.dumps(res, indent=2, default=str))
    print(pd.DataFrame(res["runs"]).drop(columns="gpu").to_string(index=False))


if __name__ == "__main__":
    main()
