"""Phase C1: komponent OOF-ları (sabit iterasiya, ES yox, 5 seed) + blend-lər (nested CV over folds). Donmuş 354-feature set, DB, yalnız train.
Holdout / application_test istifadə olunmur. Çıxış: artifacts/ensemble_c1/<tag>/<component>_seed<s>.parquet (sk_id_curr, fold, p_raw, target)
və results.json. Resumable (mövcud fayl atlanır). GPU komponentlərində gpu.lock + device assert.
  python -m src.models.ensemble_c1 --tag c1-20261202
Blend-lər RAW ehtimal üzərindədir (rank yox); stacking LogReg logit(p) feature-ları ilə."""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from . import benchmark, data_source, protocol
from .ablate import gpu_lock
from .tune_optuna import GpuMonitor, cv_eval as xgb_cv, prepare_folds
from .tune_other import cv_eval as other_cv

PREFIXES = ["w_", "trend_", "prevst_", "bureauac_"]
SEEDS = [42, 1, 2, 3, 4]
COMPONENTS = {  # ad -> (algo, device, params)
    "xgb_tuned": ("xgb", "cuda", {"max_depth": 6, "learning_rate": 0.010295816624571746, "min_child_weight": 9.549257169524862,
                                  "colsample_bytree": 0.31065301771033527, "subsample": 0.8528653567585117,
                                  "gamma": 1.2928392712342394, "reg_lambda": 10.762709530243487,
                                  "reg_alpha": 5.016309611739757, "max_bin": 256, "n_estimators": 3178}),  # B2 trial41
    "lgbm": ("lgbm", "cpu", {"num_leaves": 22, "learning_rate": 0.013210, "min_child_samples": 62, "colsample_bytree": 0.5183,
                             "subsample": 0.8205, "reg_lambda": 8.3976, "reg_alpha": 3.3493, "min_split_gain": 0.5284,
                             "n_estimators": 2266}),  # lgbm-a7 trial21 (exact params from study at runtime)
    "catboost": ("catboost", "cuda", {"iterations": 800, "learning_rate": 0.05, "depth": 6}),  # benchmark default (study <5 complete)
    "xgb_control": ("xgb", "cuda", None),  # training.yaml params
}


def lgbm_params_from_study():
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    s = optuna.load_study(study_name="lgbm-a7-frozen-v2", storage="sqlite:///artifacts/optuna/lgbm-a7-frozen-v2.db")
    best = max([t for t in s.trials if t.state.name == "COMPLETE"], key=lambda t: t.value)
    return {**best.params, "n_estimators": int(round(np.mean(best.user_attrs["best_iters"]) * 1.1))}, best.number


def run_component(name, algo, device, params, folds, y, ids, seeds, outdir):
    for s in seeds:
        f = outdir / f"{name}_seed{s}.parquet"
        if f.exists():
            continue
        t0 = time.time()
        with GpuMonitor() as mon:
            if algo == "xgb":
                oof, m, pf, _, devs = xgb_cv(folds, y, params, device, s, early_stopping=False)
            else:
                oof, m, pf, _, devs = other_cv(algo, folds, y, params, device, s, early_stopping=False)
        assert devs == {device}, f"INVALID device {devs}"
        fold = np.empty(len(y), dtype=int)
        for fd in folds:
            fold[fd["b"]] = fd["k"]
        pd.DataFrame({"sk_id_curr": np.asarray(ids), "fold": fold, "p_raw": oof, "target": np.asarray(y)}).to_parquet(f, index=False)
        print(name, s, {"auc": round(m["roc_auc"], 5), "pr": round(m["pr_auc"], 5), "s": round(time.time() - t0),
                        "device": device, "gpu": mon.summary()}, flush=True)


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def simplex(k, step=0.05):
    g = np.round(np.arange(0, 1 + 1e-9, step), 4)
    return [w for w in itertools.product(g, repeat=k) if abs(sum(w) - 1) < 1e-9]


def blends(P: np.ndarray, y: np.ndarray, fold: np.ndarray):
    """P: n x k raw ehtimal. Qaytarır dict ad -> OOF blend (nested: çəki/meta 4 fold-da, 5-ci fold-da tətbiq) və tam-data çəkiləri."""
    out = {"average": P.mean(1)}
    W = simplex(P.shape[1])
    wtd, stk = np.empty(len(y)), np.empty(len(y))
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        best = max(W, key=lambda w: roc_auc_score(y[tr], P[tr] @ np.array(w)))
        wtd[te] = P[te] @ np.array(best)
        lr = LogisticRegression(max_iter=1000).fit(_logit(P[tr]), y[tr])
        stk[te] = lr.predict_proba(_logit(P[te]))[:, 1]
    out["weighted"], out["stack"] = wtd, stk
    full_w = max(W, key=lambda w: roc_auc_score(y, P @ np.array(w)))
    full_lr = LogisticRegression(max_iter=1000).fit(_logit(P), y)
    return out, {"weights_full": list(full_w), "stack_coef": full_lr.coef_.ravel().tolist(), "stack_intercept": float(full_lr.intercept_[0])}


def analyse(outdir, names, seeds):
    res = {"per_component": {}, "blends": {}, "params_full": {}}
    for n in names:
        r = []
        for s in seeds:
            d = pd.read_parquet(outdir / f"{n}_seed{s}.parquet")
            r.append({"seed": s, "auc": roc_auc_score(d.target, d.p_raw), "pr": average_precision_score(d.target, d.p_raw)})
        df = pd.DataFrame(r)
        res["per_component"][n] = {"runs": r, "auc_mean": df.auc.mean(), "auc_std": df.auc.std(ddof=1),
                                   "pr_mean": df.pr.mean(), "pr_std": df.pr.std(ddof=1)}
    comps = [n for n in names if n != "xgb_control"]
    for s in seeds:
        ds = [pd.read_parquet(outdir / f"{n}_seed{s}.parquet") for n in comps]
        y, fold = ds[0].target.to_numpy(), ds[0].fold.to_numpy()
        assert all((d.sk_id_curr.to_numpy() == ds[0].sk_id_curr.to_numpy()).all() for d in ds)
        P = np.column_stack([d.p_raw.to_numpy() for d in ds])
        b, full = blends(P, y, fold)
        res["params_full"][s] = full
        for k, p in b.items():
            res["blends"].setdefault(k, []).append({"seed": s, "auc": roc_auc_score(y, p), "pr": average_precision_score(y, p)})
    for k, r in list(res["blends"].items()):
        df = pd.DataFrame(r)
        res["blends"][k] = {"runs": r, "auc_mean": df.auc.mean(), "auc_std": df.auc.std(ddof=1), "pr_mean": df.pr.mean(), "pr_std": df.pr.std(ddof=1)}
    single = res["per_component"]["xgb_tuned"]
    res["components_in_blend"] = comps
    res["vs_single"] = {k: {"d_auc": v["auc_mean"] - single["auc_mean"], "d_pr": v["pr_mean"] - single["pr_mean"]}
                        for k, v in res["blends"].items()}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--config", default=protocol.DEFAULT_CONFIG)
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args(argv)
    if benchmark.resolve_device("auto") != "cuda":
        raise SystemExit("BLOCKER: GPU yoxdur")
    cfg = protocol.load_config(a.config)
    outdir = Path("artifacts/ensemble_c1") / a.tag
    outdir.mkdir(parents=True, exist_ok=True)
    comps = dict(COMPONENTS)
    lp, ln = lgbm_params_from_study()
    comps["lgbm"] = ("lgbm", "cpu", lp)
    comps["xgb_control"] = ("xgb", "cuda", {"subsample": 0.8, **cfg["model_params"]["xgb"]})
    if not a.analyse_only:
        X, y, ids, _, _ = data_source.load_train_db(cfg, PREFIXES)
        assert X.shape[1] == 354, X.shape
        folds = prepare_folds(X, y, cfg["random_seed"], cfg["cv_folds"])
        for name, (algo, device, params) in comps.items():
            print("component", name, algo, device, params, flush=True)
            if device == "cuda":
                with gpu_lock():
                    run_component(name, algo, device, params, folds, y, ids, SEEDS, outdir)
            else:
                run_component(name, algo, device, params, folds, y, ids, SEEDS, outdir)
    res = analyse(outdir, list(comps), SEEDS)
    res["component_params"] = {k: {"algo": v[0], "device": v[1], "params": v[2]} for k, v in comps.items()}
    res["lgbm_trial"] = ln
    res["blend_space"] = "raw probability; weighted = simplex grid step 0.05 maximising AUC on 4 folds, applied to 5th; stack = LogReg on logit(p), nested over folds"
    (outdir / "results.json").write_text(json.dumps(res, indent=1, default=str))
    for n, v in res["per_component"].items():
        print(f"{n}: AUC {v['auc_mean']:.5f}±{v['auc_std']:.5f} PR {v['pr_mean']:.5f}±{v['pr_std']:.5f}")
    for n, v in res["blends"].items():
        print(f"blend {n}: AUC {v['auc_mean']:.5f}±{v['auc_std']:.5f} PR {v['pr_mean']:.5f}±{v['pr_std']:.5f} vs single {res['vs_single'][n]}")
    print("done ->", outdir / "results.json", flush=True)


if __name__ == "__main__":
    main()
