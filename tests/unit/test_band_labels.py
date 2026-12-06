"""Unit and UI tests for display-only risk band labels (src/evaluation/band_labels.py)."""
from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from src.evaluation.band_labels import BAND_LABELS, label, labels
from src.evaluation.risk_bands import HIGH, LOW, MEDIUM

ROOT = Path(__file__).resolve().parents[2]
APP = str(ROOT / "app" / "streamlit_app.py")


def test_exact_display_mapping():
    assert dict(BAND_LABELS) == {
        LOW: "unrisky",
        MEDIUM: "needs review",
        HIGH: "risky",
    }
    assert label("Low") == "unrisky"
    assert label("Medium") == "needs review"
    assert label("High") == "risky"
    assert labels(["Low", "Medium", "High"]) == ["unrisky", "needs review", "risky"]


def test_band_labels_immutable_and_strict():
    with pytest.raises(TypeError):
        BAND_LABELS["Low"] = "safe"  # type: ignore[index]
    for bad in ("low", "medium", "high", "unrisky", "", None, 1):
        with pytest.raises(ValueError):
            label(bad)  # type: ignore[arg-type]


def test_single_source_of_truth_no_duplicate_literals():
    """Display strings live only in src/evaluation/band_labels.py (not duplicated in app/ or src/)."""
    defining = (ROOT / "src" / "evaluation" / "band_labels.py").resolve()
    for folder in (ROOT / "src", ROOT / "app", ROOT / "api"):
        for py in folder.rglob("*.py"):
            if py.resolve() == defining:
                continue
            src = py.read_text(encoding="utf-8")
            for lit in ('"unrisky"', "'unrisky'", '"needs review"', "'needs review'"):
                assert lit not in src, f"{lit} duplicated in {py}"


@pytest.mark.parametrize("band_val", ["Low", "Medium", "High"])
def test_streamlit_single_shows_display_label_and_disclaimer(monkeypatch, band_val):
    names = ["ext_source_1", "ext_source_2", "ext_source_3", "amt_credit", "amt_annuity"]
    info = {
        "model_version": "t",
        "algorithm": "xgb",
        "created_at": "t",
        "metrics": {},
        "risk_policy_version": "v",
        "business_approval": "pending",
        "validation_status": "approved",
        "feature_count": len(names),
        "feature_names": names,
        "excluded_protected_features": ["code_gender"],
        "dev_mode": False,
        "warnings": [],
    }
    pred = {
        "prediction_id": "pid",
        "timestamp": "ts",
        "model_version": "t",
        "prediction_probability": 0.12,
        "risk_band": band_val,
        "calibrated": True,
        "disclaimer": "Qərar dəstəyidir; avtomatik təsdiq/rədd deyil.",
        "warnings": [],
    }

    def fake(method, url, **kw):
        path = url.replace("http://localhost:8000", "")
        return httpx.Response(
            200,
            json=info if path == "/model-info" else pred,
            request=httpx.Request(method, url),
        )

    monkeypatch.setattr(httpx, "request", fake)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.sidebar.radio[0].set_value("Single Applicant").run()
    for k in names:
        at.number_input(key=f"f_{k}").set_value(0.5)
    at.button[0].click().run()
    assert not at.exception
    risk_metrics = [m.value for m in at.metric if m.label == "Risk bandı"]
    assert risk_metrics and label(band_val) in risk_metrics[0]
    assert any("avtomatik" in c.value for c in at.caption)
    assert not any("rejected" in c.value.lower() for c in at.caption)


def test_streamlit_batch_shows_risk_label_column_and_disclaimer(client, monkeypatch):
    def fake(method, url, **kw):
        path = url.replace("http://localhost:8000", "")
        r = client.request(method, path, json=kw.get("json"))
        return httpx.Response(r.status_code, json=r.json(), request=httpx.Request(method, url))

    monkeypatch.setattr(httpx, "request", fake)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.sidebar.radio[0].set_value("Batch / Portfolio").run()
    at.checkbox[0].check().run()
    at.button[0].click().run()
    assert not at.exception
    df = at.dataframe[0].value
    assert "risk_label" in df.columns and "risk_band" in df.columns
    assert set(df["risk_label"]).issubset(set(BAND_LABELS.values()))
    assert any("avtomatik" in c.value for c in at.caption)
