import numpy as np
import pandas as pd
import pytest

from src.models import tune_optuna as T, tune_other as O


def _data(n=1200, seed=0):
    r = np.random.default_rng(seed)
    X = pd.DataFrame({"a": r.normal(size=n), "b": r.normal(size=n), "c": r.choice(["x", "y"], n)})
    y = pd.Series((X.a + 0.5 * r.normal(size=n) > 1.0).astype(int))
    return X, y


@pytest.mark.parametrize("algo,params,key", [("lgbm", {"num_leaves": 7, "learning_rate": 0.2}, "n_estimators"),
                                             ("catboost", {"depth": 3, "learning_rate": 0.3}, "iterations")])
def test_cv_eval_cpu_es_and_fixed(algo, params, key):
    X, y = _data()
    folds = T.prepare_folds(X, y, 42, 3)
    oof, m, pf, iters, devs = O.cv_eval(algo, folds, y, params, "cpu", 42, True)
    assert len(iters) == 3 and not np.isnan(oof).any() and m["roc_auc"] > 0.8 and devs == {"cpu"}
    _, m2, _, it2, _ = O.cv_eval(algo, folds, y, {**params, key: 25}, "cpu", 42, False)
    assert it2 == [] and m2["roc_auc"] > 0.8


def test_make_model_settings():
    c = O.make_model("catboost", {}, "cuda", 1, True)
    assert c.get_param("task_type") == "GPU" and c.get_param("border_count") == 128 and c.get_param("gpu_ram_part") == 0.6
    assert O.make_model("lgbm", {}, "cpu", 1, False).get_params()["n_jobs"] == 6
    with pytest.raises(ValueError):
        O.make_model("lgbm", {}, "cuda", 1, False)


def test_suggest_spaces():
    import optuna
    for algo in ("lgbm", "catboost"):
        t = optuna.create_study().ask()
        p = O.suggest(algo, t)
        assert "learning_rate" in p and (("depth" in p) == (algo == "catboost"))
