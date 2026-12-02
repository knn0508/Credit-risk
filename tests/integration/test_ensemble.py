"""Ensemble bundle (decisions/0006) + köhnə bundle geriyə uyğunluq. Sintetik bundle yalnız tmp_path-də (CPU)."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.isotonic import IsotonicRegression

from api import service
from api.bundle import BundleError, load_bundle
from api.main import create_app
from tests.mock.make_bundle import FEATURES, install_band_stub, make_bundle
from tests.mock.make_ensemble import make_ensemble_bundle

install_band_stub()
ROWS = [{"ext_source_2": 0.5, "credit_income_ratio": 2.0, "days_employed": -1000},
        {"ext_source_2": -1.0, "credit_income_ratio": 0.3, "days_employed": 200},
        {"ext_source_2": 1.5, "credit_income_ratio": -0.7, "days_employed": None}]


def _comp_p(d: Path, rows, subset=False):
    pre = joblib.load(d / "preprocessor.joblib")
    Xt = pre.transform(pd.DataFrame(rows, columns=FEATURES).astype("float64"))
    px = joblib.load(d / "components/xgb/model.joblib").predict_proba(Xt)[:, 1]
    pl = joblib.load(d / "components/lr/model.joblib").predict_proba(Xt[:, :2] if subset else Xt)[:, 1]
    return px, pl


def _scores(d, rows):
    b = load_bundle(d, allow_dev=True)
    return b, np.array([p.prediction_probability for p in service.score(b, rows)])


def test_average(tmp_path):
    d = make_ensemble_bundle(tmp_path / "e", "average")
    px, pl = _comp_p(d, ROWS)
    b, p = _scores(d, ROWS)
    assert b.ensemble is not None and not b.use_calibrator
    np.testing.assert_allclose(p, (px + pl) / 2, atol=1e-9)


def test_weighted(tmp_path):
    d = make_ensemble_bundle(tmp_path / "e", "weighted", weights=(0.8, 0.2))
    px, pl = _comp_p(d, ROWS)
    _, p = _scores(d, ROWS)
    np.testing.assert_allclose(p, 0.8 * px + 0.2 * pl, atol=1e-9)


def test_weighted_bad_weights_rejected(tmp_path):
    d = make_ensemble_bundle(tmp_path / "e", "weighted", weights=(0.8, 0.8))
    with pytest.raises(BundleError, match="weight"):
        load_bundle(d, allow_dev=True)


def test_stack_uses_meta_model(tmp_path):
    d = make_ensemble_bundle(tmp_path / "e", "stack")
    px, pl = _comp_p(d, ROWS)
    meta = joblib.load(d / "meta.joblib")
    _, p = _scores(d, ROWS)
    np.testing.assert_allclose(p, meta.predict_proba(np.column_stack([px, pl]))[:, 1], atol=1e-9)


def test_component_feature_subset(tmp_path):
    d = make_ensemble_bundle(tmp_path / "e", "average", subset_component=True)
    px, pl = _comp_p(d, ROWS, subset=True)
    _, p = _scores(d, ROWS)
    np.testing.assert_allclose(p, (px + pl) / 2, atol=1e-9)


def test_missing_component_file_is_bundle_error(tmp_path, monkeypatch):
    d = make_ensemble_bundle(tmp_path / "e", "average", drop_component_file=True)
    with pytest.raises(BundleError, match="lr"):
        load_bundle(d, allow_dev=True)
    monkeypatch.setenv("BUNDLE_DIR", str(d))
    monkeypatch.setenv("ALLOW_DEV", "1")
    c = TestClient(create_app())  # çökmür, 503
    assert c.get("/health").json()["model_loaded"] is False
    assert c.post("/predict", json={"applicant": ROWS[0]}).status_code == 503


def test_unknown_shap_component_rejected(tmp_path):
    d = make_ensemble_bundle(tmp_path / "e", "average", shap_component="nope")
    with pytest.raises(BundleError, match="shap_component"):
        load_bundle(d, allow_dev=True)


def test_model_info_lists_ensemble(tmp_path):
    d = make_ensemble_bundle(tmp_path / "e", "weighted", weights=(0.6, 0.4))
    c = TestClient(create_app(load_bundle(d, allow_dev=True)))
    e = c.get("/model-info").json()["ensemble"]
    assert e["type"] == "weighted" and e["shap_component"] == "xgb"
    assert e["components"] == [{"name": "xgb", "algorithm": "xgb", "weight": 0.6},
                               {"name": "lr", "algorithm": "logreg", "weight": 0.4}]


def test_default_shap_component_is_tree_even_if_linear_heavier(tmp_path):
    d = make_ensemble_bundle(tmp_path / "e", "weighted", weights=(0.1, 0.9))
    assert load_bundle(d, allow_dev=True).ensemble.shap_component == "xgb"


@pytest.mark.parametrize("kind", ["average", "weighted", "stack"])
def test_predict_and_explain_endpoints(tmp_path, kind):
    d = make_ensemble_bundle(tmp_path / "e", kind, weights=(0.6, 0.4))
    c = TestClient(create_app(load_bundle(d, allow_dev=True)))
    r = c.post("/predict", json={"applicant": ROWS[0]})
    assert r.status_code == 200 and 0 <= r.json()["prediction_probability"] <= 1
    r = c.post("/explain", json={"applicant": ROWS[0]})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["explained_component"] == "xgb" and "xgb" in j["explanation"]["note"]
    assert j["explanation"]["method"] == "shap_tree"


def test_calibrator_applied_after_blend(tmp_path):
    d = make_ensemble_bundle(tmp_path / "e", "average")
    px, pl = _comp_p(d, ROWS)
    cal = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit([0, 0.5, 1], [0, 0.2, 0.9])
    joblib.dump(cal, d / "calibrator.joblib")
    m = json.loads((d / "metadata.json").read_text())
    m["calibrated"] = True
    (d / "metadata.json").write_text(json.dumps(m))
    b, p = _scores(d, ROWS)
    assert b.use_calibrator
    np.testing.assert_allclose(p, cal.predict((px + pl) / 2), atol=1e-9)


# ---- geriyə uyğunluq: ensemble açarı olmayan bundle dəyişməz işləyir ----
def test_old_single_model_bundle_unchanged(tmp_path):
    d = make_bundle(tmp_path / "old")
    b = load_bundle(d, allow_dev=True)
    assert b.ensemble is None
    c = TestClient(create_app(b))
    assert c.get("/model-info").json()["ensemble"] is None
    j = c.post("/explain", json={"applicant": ROWS[0]}).json()
    assert j["explained_component"] is None and "Ansambl" not in j["explanation"]["note"]
    X, _ = service.to_frame(b, ROWS)
    raw = joblib.load(d / "model.joblib").predict_proba(X)[:, 1]
    cal = joblib.load(d / "calibrator.joblib").predict(raw)
    got = [p.prediction_probability for p in service.score(b, ROWS)]
    np.testing.assert_allclose(got, cal, atol=1e-12)


BASELINE = Path("artifacts/models/xgb-20261125-e5bb45f")


@pytest.mark.skipif(not (BASELINE / "metadata.json").exists(), reason="baseline bundle artifacts-də yoxdur")
def test_real_baseline_bundle_unchanged_and_cpu():
    b = load_bundle(BASELINE)
    assert b.ensemble is None and b.model.named_steps["clf"].get_xgb_params()["device"] == "cpu"
    bg = pd.read_parquet(BASELINE / "background.parquet").head(20)
    rows = [{k: (None if pd.isna(v) else v) for k, v in r.items()} for r in bg.to_dict("records")]
    got = np.array([p.prediction_probability for p in service.score(b, rows)])
    X, _ = service.to_frame(b, rows)
    ref = b.calibrator.predict(b.model.predict_proba(X)[:, 1])
    np.testing.assert_allclose(got, ref, atol=1e-12)
    assert TestClient(create_app(b)).get("/model-info").json()["ensemble"] is None
