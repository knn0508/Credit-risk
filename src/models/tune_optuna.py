"""Optuna tuning (XGBoost GPU). Yalnız train hissəsində 5-fold CV; holdout / application_test istifadə olunmur.

Early stopping YALNIZ hər CV fold-un train hissəsinin daxili validation (10%) hissəsində (outer valid fold-a toxunmur).
Preprocessing (OrdinalEncoder) hər fold-da yalnız fold-train-də fit olunur.

  python -m src.models.tune_optuna --n-trials 50 --study-name xgb-sanity-v1 --device cuda
  python -m src.models.tune_optuna --study-name xgb-sanity-v1 --remeasure-top 3 --seeds 1 2 3 --n-trials 0
Başqa feature set üçün: --config configs/training_xxx.yaml və/və ya --drop col1 col2.
"""
import argparse
import gc
import json
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from . import benchmark, protocol

MAX_ESTIMATORS = 4000
ES_ROUNDS = 100
INNER_FRAC = 0.10


# ---------------------------------------------------------------- helpers
def encode_fold(Xa: pd.DataFrame, Xb: pd.DataFrame):
    """OrdinalEncoder yalnız Xa-da fit (fold-train). Float32 qaytarır."""
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OrdinalEncoder
    cat = Xa.select_dtypes(exclude="number").columns.tolist()
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
    pre = ColumnTransformer([("cat", enc, cat)], remainder="passthrough", verbose_feature_names_out=False)
    pre.set_output(transform="pandas")
    return pre.fit_transform(Xa).astype("float32"), pre.transform(Xb).astype("float32")


def prepare_folds(Xt: pd.DataFrame, yt, seed: int, n_splits: int):
    y = np.asarray(yt)
    folds = []
    for k, a, b in protocol.cv_folds(y, seed, n_splits):
        Xa, Xb = encode_fold(Xt.iloc[a], Xt.iloc[b])
        folds.append({"k": k, "a": a, "b": b, "Xa": Xa, "Xb": Xb})
    return folds


def booster_device(clf) -> str:
    cfg = json.loads(clf.get_booster().save_config())
    return str(cfg["learner"]["generic_param"].get("device", "?")).split(":")[0]


def make_xgb(params: dict, device: str, seed: int, early_stopping: bool, extra: dict | None = None):
    from xgboost import XGBClassifier
    p = {"tree_method": "hist", "device": device, "random_state": seed, "n_jobs": -1, **(extra or {}), **params}
    if early_stopping:
        p.update(n_estimators=MAX_ESTIMATORS, early_stopping_rounds=ES_ROUNDS, eval_metric="auc")
    return XGBClassifier(**p)


def cv_eval(folds, yt, params: dict, device: str, seed: int, early_stopping: bool = True,
            trial=None, extra: dict | None = None):
    """Qaytarır: oof(p_raw), metrics, per-fold list, best_iterations, devices. Pruning: fold-orta AUC."""
    y = np.asarray(yt)
    oof = np.full(len(y), np.nan)
    per_fold, iters, devs = [], [], set()
    for f in folds:
        a, b = f["a"], f["b"]
        if early_stopping:
            ia, iv = train_test_split(np.arange(len(a)), test_size=INNER_FRAC, stratify=y[a], random_state=seed)
            clf = make_xgb(params, device, seed, True, extra)
            clf.fit(f["Xa"].iloc[ia], y[a][ia], eval_set=[(f["Xa"].iloc[iv], y[a][iv])], verbose=False)
            iters.append(int(clf.best_iteration) + 1)
        else:
            clf = make_xgb(params, device, seed, False, extra)
            clf.fit(f["Xa"], y[a], verbose=False)
        devs.add(booster_device(clf))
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
    metrics = {"roc_auc": roc_auc_score(y, oof), "pr_auc": average_precision_score(y, oof)}
    return oof, metrics, per_fold, iters, devs


def ece(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y), np.asarray(p)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == i].mean() - p[idx == i].mean()) * (idx == i).mean() for i in range(bins) if (idx == i).any()))


class GpuMonitor:
    """Fon thread: nvidia-smi util/temperatur/yaddaş maksimumları (GPU util ~0 = CPU-da işləyir)."""

    def __init__(self, every: float = 5.0):
        self.every, self.samples, self._stop = every, [], threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,memory.used,clocks.sm",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
                self.samples.append([float(v) for v in o.strip().split(",")])
            except Exception:
                pass
            self._stop.wait(self.every)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join(timeout=15)

    def summary(self) -> dict:
        if not self.samples:
            return {}
        s = np.array(self.samples)
        return {"util_mean": round(s[:, 0].mean(), 1), "util_max": s[:, 0].max(), "temp_max": s[:, 1].max(),
                "mem_max_mib": s[:, 2].max(), "sm_clock_min": s[:, 3].min(), "sm_clock_max": s[:, 3].max()}


def load_train_part(config: str, drop: list[str], source: str = "parquet", include_prefixes=(), exclude_prefixes=(),
                    feature_groups=None):
    from . import data_source
    cfg = protocol.load_config(config)
    Xt, yt, _, _, _ = data_source.load_train(cfg, source, include_prefixes, exclude_prefixes, feature_groups, drop)
    return cfg, Xt, yt


def suggest(trial, max_bin: int) -> dict:
    return {
        "max_depth": trial.suggest_int("max_depth", 4, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.05, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 300, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 0.8),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 50.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "max_bin": max_bin,
    }


def is_oom(e: Exception) -> bool:
    s = str(e).lower()
    return "out of memory" in s or "cudaerrormemoryallocation" in s or "bad_alloc" in s


def main(argv=None):
    """cuda-da GPU lock (artifacts/gpu.lock) götürür."""
    from .ablate import gpu_lock
    if "cuda" in (argv if argv is not None else __import__("sys").argv):
        with gpu_lock():
            return _main(argv)
    return _main(argv)


def _main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trials", type=int, default=50)
    ap.add_argument("--timeout", type=int, default=None, help="saniyə")
    ap.add_argument("--study-name", required=True)
    ap.add_argument("--storage", default=None, help="default sqlite:///artifacts/optuna/<study>.db")
    ap.add_argument("--device", choices=["cuda", "cpu"], required=True, help="açıq; auto yoxdur")
    ap.add_argument("--config", default=protocol.DEFAULT_CONFIG, help="feature set/data üçün training config")
    from . import data_source
    data_source.add_data_args(ap)
    ap.add_argument("--max-bin", type=int, default=256)
    ap.add_argument("--enqueue", default=None, help="JSON: birinci trial kimi növbəyə qoyulan params (yalnız boş study-də)")
    ap.add_argument("--remeasure-top", type=int, default=0)
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3])
    a = ap.parse_args(argv)
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    if a.device == "cuda" and benchmark.resolve_device("auto") != "cuda":
        raise SystemExit("BLOCKER: --device cuda istənilib, GPU yoxdur (səssiz CPU fallback qadağandır)")
    cfg, Xt, yt = load_train_part(a.config, a.drop, a.source, a.include_prefixes, a.exclude_prefixes, a.feature_groups)
    seed = cfg["random_seed"]
    print(f"device={a.device} rows={len(Xt)} features={Xt.shape[1]} pos={yt.mean():.4f}", flush=True)
    folds = prepare_folds(Xt, yt, seed, cfg["cv_folds"])

    Path("artifacts/optuna").mkdir(parents=True, exist_ok=True)
    storage = a.storage or f"sqlite:///artifacts/optuna/{a.study_name}.db"
    study = optuna.create_study(study_name=a.study_name, storage=storage, load_if_exists=True, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1))
    state = {"max_bin": a.max_bin}
    if a.enqueue and not study.trials:
        study.enqueue_trial({k: v for k, v in json.loads(Path(a.enqueue).read_text()).items() if k != "max_bin"})

    def objective(trial):
        t0 = time.time()
        params = suggest(trial, state["max_bin"])
        mon = GpuMonitor()
        try:
            with mon:
                _, m, pf, iters, devs = cv_eval(folds, yt, params, a.device, seed, True, trial)
        except Exception as e:  # CUDA OOM = failed/pruned trial, crash yox
            gc.collect()
            if is_oom(e):
                state["max_bin"] = max(32, state["max_bin"] // 2)
                trial.set_user_attr("oom", True)
                print(f"OOM trial {trial.number}: max_bin -> {state['max_bin']}", flush=True)
                raise optuna.TrialPruned()
            raise
        if devs != {a.device}:
            raise RuntimeError(f"INVALID: booster device {devs} != {a.device}")
        trial.set_user_attr("pr_auc", m["pr_auc"])
        trial.set_user_attr("fold_std", float(np.std([r["roc_auc"] for r in pf], ddof=1)))
        trial.set_user_attr("best_iters", iters)
        trial.set_user_attr("seconds", round(time.time() - t0, 1))
        trial.set_user_attr("device", sorted(devs)[0])
        trial.set_user_attr("gpu", mon.summary())
        print(f"trial {trial.number}: auc={m['roc_auc']:.4f} pr={m['pr_auc']:.4f} iters={iters} "
              f"{time.time()-t0:.0f}s gpu={mon.summary()}", flush=True)
        gc.collect()
        return m["roc_auc"]

    if a.n_trials > 0:
        done = len([t for t in study.trials if t.state.is_finished()])
        todo = max(0, a.n_trials - done)  # resumable: n-trials = ümumi hədəf
        print(f"study {a.study_name}: {done} bitmiş, {todo} qalan", flush=True)
        if todo:
            study.optimize(objective, n_trials=todo, timeout=a.timeout, n_jobs=1, gc_after_trial=True)

    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    complete.sort(key=lambda t: -t.value)
    summary = {"study": a.study_name, "config": a.config, "drop": a.drop, "device": a.device,
               "n_trials": len(study.trials), "n_complete": len(complete),
               "n_pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
               "n_fail": sum(t.state == optuna.trial.TrialState.FAIL for t in study.trials),
               "top": [{"number": t.number, "roc_auc": t.value, "pr_auc": t.user_attrs.get("pr_auc"),
                        "fold_std": t.user_attrs.get("fold_std"), "params": t.params,
                        "best_iters": t.user_attrs.get("best_iters"), "seconds": t.user_attrs.get("seconds")}
                       for t in complete[:10]]}
    if a.remeasure_top and complete:
        summary["remeasure"] = remeasure(folds, yt, complete[:a.remeasure_top], a.seeds, a.device, state["max_bin"], cfg)
    out = Path("artifacts/optuna") / f"{a.study_name}_summary.json"
    out.write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "top"}, indent=1, default=str))
    print("top:", *[f"#{t['number']} auc={t['roc_auc']:.4f} pr={t['pr_auc']:.4f}" for t in summary["top"][:5]])
    print("summary ->", out)


def remeasure(folds, yt, trials, seeds, device, max_bin, cfg):
    """Top-N + baseline: sabit n_estimators (early stopping YOX; baseline ilə eyni protokol), fərqli model seed-ləri.
    Split/fold-lar eyni (seed 42). n_estimators = ort. best_iter / (1-INNER_FRAC) * ... → ort. best_iter * 1.1."""
    rows = []
    base = {"subsample": 0.8, **cfg["model_params"]["xgb"]}  # benchmark.make default-ları ilə eyni
    cands = [("baseline", base)]
    for t in trials:
        p = {k: v for k, v in t.params.items()}
        p["max_bin"] = max_bin
        p["n_estimators"] = int(round(np.mean(t.user_attrs["best_iters"]) * 1.1))
        cands.append((f"trial{t.number}", p))
    for name, p in cands:
        res = []
        for s in seeds:
            t0 = time.time()
            _, m, pf, _, devs = cv_eval(folds, yt, p, device, s, early_stopping=False)
            assert devs == {device}, devs
            res.append({"seed": s, "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"], "seconds": round(time.time() - t0)})
            print(name, res[-1], flush=True)
        r = pd.DataFrame(res)
        rows.append({"name": name, "params": p, "runs": res, "auc_mean": r.roc_auc.mean(), "auc_std": r.roc_auc.std(ddof=1),
                     "pr_mean": r.pr_auc.mean(), "pr_std": r.pr_auc.std(ddof=1)})
    return rows


if __name__ == "__main__":
    main()
