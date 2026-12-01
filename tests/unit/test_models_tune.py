import numpy as np
import pandas as pd
import pytest

from src.models import experiments, tune_optuna as T


def _data(n=1500, seed=0):
    r = np.random.default_rng(seed)
    X = pd.DataFrame({"a": r.normal(size=n), "b": r.normal(size=n), "cat": r.choice(["x", "y", "z"], n)})
    X.iloc[::13, 0] = np.nan
    y = pd.Series((X.a.fillna(0) + 0.5 * r.normal(size=n) > 1.0).astype(int))
    return X, y


def _gpu():
    try:
        import xgboost as xgb
        xgb.XGBClassifier(device="cuda", n_estimators=1).fit(np.random.rand(50, 2), np.arange(50) % 2)
        return True
    except Exception:
        return False


def test_encode_fold_fit_on_train_only():
    Xa = pd.DataFrame({"c": ["a", "b", "a"], "n": [1.0, 2.0, 3.0]})
    Xb = pd.DataFrame({"c": ["a", "zzz", None], "n": [1.0, 2.0, 3.0]})
    ea, eb = T.encode_fold(Xa, Xb)
    assert ea.dtypes.eq("float32").all() and eb["c"].tolist() == [0.0, -1.0, -1.0]  # unseen/missing → -1


def test_cv_eval_cpu_es_and_fixed():
    X, y = _data()
    folds = T.prepare_folds(X, y, 42, 3)
    p = {"max_depth": 3, "learning_rate": 0.3, "max_bin": 64}
    oof, m, pf, iters, devs = T.cv_eval(folds, y, p, "cpu", 42, early_stopping=True)
    assert not np.isnan(oof).any() and m["roc_auc"] > 0.8 and len(iters) == 3 and devs == {"cpu"}
    _, m2, _, it2, _ = T.cv_eval(folds, y, {**p, "n_estimators": 20}, "cpu", 42, early_stopping=False)
    assert it2 == [] and m2["roc_auc"] > 0.8


def test_cv_eval_monotone_dict_accepted():
    X, y = _data()
    folds = T.prepare_folds(X, y, 42, 3)
    _, m, *_ = T.cv_eval(folds, y, {"n_estimators": 20, "max_depth": 3}, "cpu", 42, False,
                         extra={"monotone_constraints": {"a": 1}})
    assert m["roc_auc"] > 0.8


def test_ece_perfect_and_bad():
    y = np.array([0] * 50 + [1] * 50)
    assert T.ece(y, np.where(y == 1, 0.95, 0.05)) < 0.06
    assert T.ece(y, np.full(100, 0.95)) > 0.4


def test_sign_check():
    X, y = _data()
    r = experiments.verify_signs(X, y, ["a"])
    assert r["a"]["spearman"] > 0


def test_oom_detect():
    assert T.is_oom(RuntimeError("CUDA error: out of memory")) and not T.is_oom(RuntimeError("x"))


@pytest.mark.skipif(not _gpu(), reason="GPU yoxdur")
def test_cv_eval_gpu_device_reported():
    X, y = _data()
    folds = T.prepare_folds(X, y, 42, 3)
    *_, devs = T.cv_eval(folds, y, {"n_estimators": 10, "max_depth": 3}, "cuda", 42, False)
    assert devs == {"cuda"}
