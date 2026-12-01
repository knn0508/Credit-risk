"""Phase B1 ablation runner. Baza B1 = v1 sütunları (annuity-siz, decisions/0007), DB mənbəyi, training.yaml params, sabit n_estimators.
Hər variant üçün 5-fold CV yalnız train hissəsində; holdout/test istifadə olunmur. GPU lock + cuda assert.
  python -m src.models.ablate --stage seed42 --tag b1          # B1 (seeds 42,1,2) + bütün variantlar seed 42
  python -m src.models.ablate --stage remeasure --tag b1       # meyar keçənləri seed 1,2-də
Nəticə: artifacts/ablation_b1/<tag>.json (yeni, unikal ad). Variant adları: VARIANTS."""
import argparse
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import benchmark, data_source, protocol
from .tune_optuna import GpuMonitor, cv_eval, ece, prepare_folds

LOCK = "artifacts/gpu.lock"
SEEDS = [42, 1, 2]
SCREEN = {"roc_auc": 0.0007, "pr_auc": 0.002}   # re-measure hədləri (seed 42 delta)
ACCEPT = {"roc_auc": 0.001, "pr_auc": 0.003}
LEAK = 0.02


def variants() -> dict:
    """ad -> dict(include=[...], groups=[...], removal=<qrup adı>|None)."""
    from src.features import FEATURE_GROUPS
    from src.features.removal_groups import REMOVAL_GROUPS
    v = {"B1": {}}
    for p in ("w_", "trend_", "prevst_", "bureauac_"):
        v[f"add_{p}"] = {"include": [p]}
    v["add_w_trend"] = {"include": ["w_", "trend_"]}   # B1 sonrası əlavə: pozitiv qrupların birləşməsi
    v["add_v2_all"] = {"include": ["w_", "trend_", "prevst_", "bureauac_"]}
    for g in FEATURE_GROUPS:
        v[f"cand_{g}"] = {"groups": [g]}
    v["cand_add_all"] = {"groups": list(FEATURE_GROUPS)}
    for r in REMOVAL_GROUPS:
        v[r] = {"removal": r}
    return v


@contextmanager
def gpu_lock(path=LOCK, wait=60, tries=120):
    """Atomik lock faylı; varsa gözlə. Çıxışda silinir."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    for _ in range(tries):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"agent04 pid={os.getpid()}".encode())
            os.close(fd)
            break
        except FileExistsError:
            print("gpu.lock mövcuddur, gözləyirəm", flush=True)
            time.sleep(wait)
    else:
        raise SystemExit("BLOCKER: gpu.lock alına bilmədi")
    try:
        yield
    finally:
        Path(path).unlink(missing_ok=True)


def baseline_params(cfg):
    return {"subsample": 0.8, **cfg["model_params"]["xgb"]}  # benchmark.make default-ları ilə eyni


def build_variant(cfg, name, spec, db_path=None):
    drop = []
    if spec.get("removal"):
        from src.features.removal_groups import removal_columns
        drop = removal_columns(spec["removal"])
    # removal sütunlarından yalnız mövcud olanlar (0007 ilə artıq çıxarılmışlar atlanır)
    X0, y, ids, fold, split = data_source.load_train_db(cfg, spec.get("include", ()), (), spec.get("groups"), (), db_path)
    skipped = [c for c in drop if c not in X0.columns]
    X = X0.drop(columns=[c for c in drop if c in X0.columns])
    return X, y, fold, skipped


def run_variant(cfg, name, spec, seeds, device, db_path=None):
    X, y, _fold, skipped = build_variant(cfg, name, spec, db_path)
    folds = prepare_folds(X, y, cfg["random_seed"], cfg["cv_folds"])
    p = baseline_params(cfg)
    runs = []
    for s in seeds:
        t0 = time.time()
        with GpuMonitor() as mon:
            oof, m, pf, _, devs = cv_eval(folds, y, p, device, s, early_stopping=False)
        assert devs == {device}, f"INVALID device {devs}"
        runs.append({"seed": s, "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"],
                     "fold_std": float(np.std([r["roc_auc"] for r in pf], ddof=1)),
                     "ece": ece(y, oof), "seconds": round(time.time() - t0), "gpu": mon.summary()})
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in runs[-1].items() if k != "gpu"},
              "n_features", X.shape[1], flush=True)
    return {"name": name, "spec": spec, "n_features": X.shape[1], "skipped_removal_cols": skipped, "device": device, "runs": runs}


def delta(res, ref, seeds):
    """Ortalama delta vs B1 (yalnız ortaq seed-lər)."""
    a = {r["seed"]: r for r in res["runs"]}
    b = {r["seed"]: r for r in ref["runs"]}
    s = [x for x in seeds if x in a and x in b]
    return {"seeds": s, "d_auc": float(np.mean([a[i]["roc_auc"] - b[i]["roc_auc"] for i in s])),
            "d_pr": float(np.mean([a[i]["pr_auc"] - b[i]["pr_auc"] for i in s]))}


def decide(d):
    ok = (d["d_auc"] >= ACCEPT["roc_auc"] and d["d_pr"] > -1e-4) or (d["d_pr"] >= ACCEPT["pr_auc"] and d["d_auc"] > -1e-4)
    return "accept" if ok else "reject"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["seed42", "remeasure"], required=True)
    ap.add_argument("--tag", required=True, help="unikal; nəticə artifacts/ablation_b1/<tag>.json")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--config", default=protocol.DEFAULT_CONFIG)
    ap.add_argument("--only", nargs="*", default=None, help="yalnız bu variantlar")
    a = ap.parse_args(argv)
    if a.device == "cuda" and benchmark.resolve_device("auto") != "cuda":
        raise SystemExit("BLOCKER: GPU yoxdur (səssiz CPU fallback qadağandır)")
    cfg = protocol.load_config(a.config)
    allv = variants()
    out = Path("artifacts/ablation_b1")
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{a.tag}.json"
    state = json.loads(f.read_text()) if f.exists() else {"results": {}}
    with gpu_lock():
        if a.stage == "seed42":
            todo = [n for n in (a.only or list(allv)) if n != "B1"]
            if "B1" not in state["results"]:
                state["results"]["B1"] = run_variant(cfg, "B1", allv["B1"], SEEDS, a.device)
                f.write_text(json.dumps(state, indent=1, default=str))
            ref = state["results"]["B1"]
            for n in todo:
                if n in state["results"]:
                    continue
                r = run_variant(cfg, n, allv[n], [42], a.device)
                r["delta"] = delta(r, ref, [42])
                print("DELTA", n, r["delta"], flush=True)
                state["results"][n] = r
                f.write_text(json.dumps(state, indent=1, default=str))
                if r["delta"]["d_auc"] > LEAK or r["delta"]["d_pr"] > LEAK:
                    raise SystemExit(f"BLOCKER: jump > +{LEAK} in {n}: {r['delta']} (leakage?)")
        else:
            ref = state["results"]["B1"]
            for n, r in list(state["results"].items()):
                if n == "B1" or len(r["runs"]) > 1:
                    continue
                d = r["delta"]
                if d["d_auc"] >= SCREEN["roc_auc"] or d["d_pr"] >= SCREEN["pr_auc"]:
                    more = run_variant(cfg, n, allv[n], [1, 2], a.device)
                    r["runs"] += more["runs"]
                    r["delta"] = delta(r, ref, SEEDS)
                    print("DELTA(3 seeds)", n, r["delta"], flush=True)
                    f.write_text(json.dumps(state, indent=1, default=str))
    for n, r in state["results"].items():
        d = r.get("delta")
        if d:
            r["decision"] = decide(d) if len(r["runs"]) >= 3 else ("screen-reject" if r["name"] != "B1" else "ref")
    f.write_text(json.dumps(state, indent=1, default=str))
    print("done ->", f)


if __name__ == "__main__":
    main()
