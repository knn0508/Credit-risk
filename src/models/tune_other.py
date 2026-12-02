"""A7: LightGBM (CPU, n_jobs<=6) və CatBoost (GPU, gpu_ram_part 0.6, border_count 128) Optuna tuning — tune_optuna ilə EYNİ protokol
(DB mənbəyi, yalnız train hissəsi, 5-fold, early stopping yalnız fold-train daxili 10%, TPE seed 42, MedianPruner, SQLite study).
  python -m src.models.tune_other --algo lgbm --device cpu --n-trials 30 --study-name lgbm-a7 --source db --include-prefixes w_ trend_ prevst_ bureauac_ --remeasure-top 3 --seeds 42 1 2 3
  python -m src.models.tune_other --algo catboost --device cuda ...
Control = benchmark.make default params (training.yaml-da lgbm/catboost params yoxdur), sabit n_estimators."""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from . import benchmark, protocol
from .tune_optuna import ES_ROUNDS, INNER_FRAC, MAX_ESTIMATORS, GpuMonitor, is_oom, load_train_part, prepare_folds

N_JOBS = 6
CONTROL = {  # benchmark.make default-ları
    "lgbm": {"n_estimators": 600, "learning_rate": 0.03, "num_leaves": 31, "colsample_bytree": 0.5, "subsample": 0.8,
             "subsample_freq": 1, "min_child_samples": 100},
    "catboost": {"iterations": 800, "learning_rate": 0.05, "depth": 6},
}


def make_model(algo, params, device, seed, early_stopping):
    if algo == "lgbm":
        if device != "cpu":
            raise ValueError("lgbm yalnız CPU")
        from lightgbm import LGBMClassifier
        p = {"subsample_freq": 1, "random_state": seed, "verbose": -1, "n_jobs": N_JOBS, **params}
        if early_stopping:
            p["n_estimators"] = MAX_ESTIMATORS
        return LGBMClassifier(**p)
    from catboost import CatBoostClassifier
    p = {"random_seed": seed, "verbose": 0, "allow_writing_files": False, "thread_count": N_JOBS,
         "task_type": "GPU" if device == "cuda" else "CPU", "border_count": 128, "gpu_ram_part": 0.6, **params}
    if device != "cuda":
        p.pop("gpu_ram_part")
    if early_stopping:
        p.update(iterations=MAX_ESTIMATORS, od_type="Iter", od_wait=ES_ROUNDS, eval_metric="AUC")
    return CatBoostClassifier(**p)


def fit_es(algo, clf, Xa, ya, Xv, yv):
    if algo == "lgbm":
        import lightgbm as lgb
        clf.fit(Xa, ya, eval_set=[(Xv, yv)], eval_metric="auc", callbacks=[lgb.early_stopping(ES_ROUNDS, verbose=False)])
        return int(clf.best_iteration_)
    clf.fit(Xa, ya, eval_set=(Xv, yv), use_best_model=True, verbose=False)
    return int(clf.get_best_iteration()) + 1


def used_device(algo, clf) -> str:
    return "cpu" if algo == "lgbm" else ("cuda" if clf.get_param("task_type") == "GPU" else "cpu")


def cv_eval(algo, folds, yt, params, device, seed, early_stopping=True, trial=None):
    y = np.asarray(yt)
    oof = np.full(len(y), np.nan)
    per_fold, iters, devs = [], [], set()
    for f in folds:
        a, b = f["a"], f["b"]
        clf = make_model(algo, params, device, seed, early_stopping)
        if early_stopping:
            ia, iv = train_test_split(np.arange(len(a)), test_size=INNER_FRAC, stratify=y[a], random_state=seed)
            iters.append(fit_es(algo, clf, f["Xa"].iloc[ia], y[a][ia], f["Xa"].iloc[iv], y[a][iv]))
        else:
            clf.fit(f["Xa"], y[a]) if algo == "lgbm" else clf.fit(f["Xa"], y[a], verbose=False)
        devs.add(used_device(algo, clf))
        p = clf.predict_proba(f["Xb"])[:, 1]
        oof[b] = p
        per_fold.append({"fold": f["k"], "roc_auc": roc_auc_score(y[b], p), "pr_auc": average_precision_score(y[b], p)})
        del clf
        gc.collect()
        if trial is not None:
            trial.report(float(np.mean([r["roc_auc"] for r in per_fold])), f["k"])
            if trial.should_prune():
                import optuna
                raise optuna.TrialPruned()
    return oof, {"roc_auc": roc_auc_score(y, oof), "pr_auc": average_precision_score(y, oof)}, per_fold, iters, devs


def suggest(algo, trial):
    if algo == "lgbm":
        return {"num_leaves": trial.suggest_int("num_leaves", 15, 127, log=True),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.05, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 20, 400, log=True),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 0.8),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 50.0, log=True),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 1.0)}
    return {"depth": trial.suggest_int("depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 50.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.1, 10.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 3.0)}


def remeasure(algo, folds, yt, trials, seeds, device):
    key = "n_estimators" if algo == "lgbm" else "iterations"
    cands = [("control", dict(CONTROL[algo]))]
    for t in trials:
        p = dict(t.params)
        p[key] = int(round(np.mean(t.user_attrs["best_iters"]) * 1.1))
        cands.append((f"trial{t.number}", p))
    rows = []
    for name, p in cands:
        res = []
        for s in seeds:
            t0 = time.time()
            _, m, _, _, devs = cv_eval(algo, folds, yt, p, device, s, early_stopping=False)
            assert devs == {device}, devs
            res.append({"seed": s, "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"], "seconds": round(time.time() - t0)})
            print(name, res[-1], flush=True)
        r = pd.DataFrame(res)
        rows.append({"name": name, "params": p, "runs": res, "auc_mean": r.roc_auc.mean(), "auc_std": r.roc_auc.std(ddof=1),
                     "pr_mean": r.pr_auc.mean(), "pr_std": r.pr_auc.std(ddof=1)})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["lgbm", "catboost"], required=True)
    ap.add_argument("--device", choices=["cuda", "cpu"], required=True)
    ap.add_argument("--n-trials", type=int, default=30)
    ap.add_argument("--timeout", type=int, default=None)
    ap.add_argument("--study-name", required=True)
    ap.add_argument("--config", default=protocol.DEFAULT_CONFIG)
    ap.add_argument("--remeasure-top", type=int, default=0)
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 1, 2, 3])
    from . import data_source
    data_source.add_data_args(ap)
    a = ap.parse_args(argv)
    if (a.algo == "lgbm") != (a.device == "cpu"):
        raise SystemExit("lgbm → --device cpu, catboost → --device cuda (explicit)")
    if a.device == "cuda" and benchmark.resolve_device("auto") != "cuda":
        raise SystemExit("BLOCKER: GPU yoxdur (səssiz CPU fallback qadağandır)")
    from contextlib import nullcontext
    from .ablate import gpu_lock
    with (gpu_lock() if a.device == "cuda" else nullcontext()):
        _run(a)


def _run(a):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cfg, Xt, yt = load_train_part(a.config, a.drop, a.source, a.include_prefixes, a.exclude_prefixes, a.feature_groups)
    seed = cfg["random_seed"]
    print(f"algo={a.algo} device={a.device} rows={len(Xt)} features={Xt.shape[1]}", flush=True)
    folds = prepare_folds(Xt, yt, seed, cfg["cv_folds"])
    Path("artifacts/optuna").mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(study_name=a.study_name, storage=f"sqlite:///artifacts/optuna/{a.study_name}.db",
                                load_if_exists=True, direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=6, n_warmup_steps=1))

    def objective(trial):
        t0 = time.time()
        params = suggest(a.algo, trial)
        try:
            with GpuMonitor() as mon:
                _, m, pf, iters, devs = cv_eval(a.algo, folds, yt, params, a.device, seed, True, trial)
        except Exception as e:
            gc.collect()
            if is_oom(e) or "out of memory" in str(e).lower():
                trial.set_user_attr("oom", True)
                print(f"OOM trial {trial.number}", flush=True)
                raise optuna.TrialPruned()
            raise
        if devs != {a.device}:
            raise RuntimeError(f"INVALID device {devs}")
        trial.set_user_attr("pr_auc", m["pr_auc"])
        trial.set_user_attr("fold_std", float(np.std([r["roc_auc"] for r in pf], ddof=1)))
        trial.set_user_attr("best_iters", iters)
        trial.set_user_attr("seconds", round(time.time() - t0, 1))
        trial.set_user_attr("gpu", mon.summary())
        print(f"trial {trial.number}: auc={m['roc_auc']:.4f} pr={m['pr_auc']:.4f} iters={iters} {time.time()-t0:.0f}s "
              f"dev={sorted(devs)[0]} gpu={mon.summary()}", flush=True)
        return m["roc_auc"]

    todo = max(0, a.n_trials - len([t for t in study.trials if t.state.is_finished()]))
    print(f"study {a.study_name}: {todo} qalan", flush=True)
    if todo:
        study.optimize(objective, n_trials=todo, timeout=a.timeout, n_jobs=1, gc_after_trial=True)
    complete = sorted([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE], key=lambda t: -t.value)
    S = optuna.trial.TrialState
    summary = {"study": a.study_name, "algo": a.algo, "device": a.device, "n_features": Xt.shape[1], "n_trials": len(study.trials),
               "n_complete": len(complete), "n_pruned": sum(t.state == S.PRUNED for t in study.trials),
               "n_fail": sum(t.state == S.FAIL for t in study.trials),
               "top": [{"number": t.number, "roc_auc": t.value, "pr_auc": t.user_attrs.get("pr_auc"),
                        "fold_std": t.user_attrs.get("fold_std"), "params": t.params, "best_iters": t.user_attrs.get("best_iters"),
                        "seconds": t.user_attrs.get("seconds")} for t in complete[:10]]}
    if a.remeasure_top and complete:
        summary["remeasure"] = remeasure(a.algo, folds, yt, complete[:a.remeasure_top], a.seeds, a.device)
    out = Path("artifacts/optuna") / f"{a.study_name}_summary.json"
    out.write_text(json.dumps(summary, indent=2, default=str))
    print("top:", *[f"#{t['number']} auc={t['roc_auc']:.4f} pr={t['pr_auc']:.4f}" for t in summary["top"][:5]])
    print("summary ->", out, flush=True)


if __name__ == "__main__":
    main()
