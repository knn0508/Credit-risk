import numpy as np

from src.models import ensemble_c1 as E


def test_simplex_sums_to_one():
    W = E.simplex(3, 0.25)
    assert all(abs(sum(w) - 1) < 1e-9 for w in W) and (1.0, 0.0, 0.0) in W and len(W) == 15


def test_blends_nested_shapes_and_quality():
    r = np.random.default_rng(0)
    n = 2000
    y = (r.random(n) < 0.2).astype(int)
    good = np.clip(0.2 + 0.3 * (y - 0.2) + r.normal(0, 0.15, n), 0.01, 0.99)
    noise = r.random(n)
    P = np.column_stack([good, noise])
    fold = np.arange(n) % 5
    out, full = E.blends(P, y, fold)
    from sklearn.metrics import roc_auc_score
    assert set(out) == {"average", "weighted", "stack"} and all(len(v) == n for v in out.values())
    assert roc_auc_score(y, out["weighted"]) >= roc_auc_score(y, out["average"])
    assert full["weights_full"][0] > full["weights_full"][1]
