import numpy as np
import pandas as pd

from src.evaluation.proxy_audit import (disparity, feature_group, group_importance, proxy_correlations,
                                        subgroup_delta)
from src.evaluation.thresholds import band_stats, is_monotone


def _tab(high, auc, gap, n=(2000, 2000)):
    return pd.DataFrame({"group": ["A", "B"], "n": list(n), "default_rate": [0.1, 0.05], "mean_p_cal": [0.1, 0.05],
                         "calib_gap": gap, "high_share": high, "auc": auc})


def test_subgroup_delta_and_disparity():
    new, old = _tab([0.2, 0.1], [0.78, "insufficient"], [0.01, -0.02]), _tab([0.15, 0.1], [0.75, 0.70], [0.0, 0.0])
    d = subgroup_delta(new, old)
    assert np.allclose(d.d_high_share, [0.05, 0.0])
    assert np.isclose(d.d_auc[0], 0.03) and np.isnan(d.d_auc[1])
    s = disparity(new)
    assert np.isclose(s["high_share_range"], 0.1) and np.isclose(s["max_abs_calib_gap"], 0.02)
    assert np.isnan(s["auc_range"]) or s["auc_range"] == 0.0  # only one numeric AUC
    assert disparity(_tab([0.2, 0.1], [0.7, 0.8], [0, 0], n=(10, 10)))["groups"] == 0


def test_feature_group_and_group_importance():
    assert [feature_group(f) for f in ["w_inst_3m_cnt", "trend_x", "prevst_a", "bureauac_b", "ft_c", "amt_credit"]] == \
        ["w_", "trend_", "prevst_", "bureauac_", "ft_", "v1"]
    imp = pd.Series({"w_a": 1.0, "w_b": 1.0, "amt_credit": 2.0})
    g = group_importance(imp)
    assert g.loc["w_", "n_features"] == 2 and np.isclose(g.loc["w_", "share"], 0.5) and np.isclose(g.share.sum(), 1)


def test_proxy_correlations_ranks_strongest_first():
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    X = pd.DataFrame({"noise": rng.normal(size=500), "neg": -a + rng.normal(0, 0.1, 500), "const": 1.0})
    X.loc[:10, "neg"] = np.nan
    r = proxy_correlations(X, a)
    assert r.feature[0] == "neg" and r.rho[0] < -0.9 and "const" not in set(r.feature)


def test_is_monotone():
    y = np.array([0] * 8 + [1] * 2 + [0] * 6 + [1] * 4)
    p = np.r_[np.full(10, 0.01), np.full(10, 0.5)]
    assert not is_monotone(band_stats(y, p, 0.02, 0.6))  # empty High band
    y2 = np.array([0, 0, 0, 0, 1, 0, 0, 1, 1, 1])
    p2 = np.linspace(0.01, 0.9, 10)
    assert is_monotone(band_stats(y2, p2, 0.2, 0.6))
