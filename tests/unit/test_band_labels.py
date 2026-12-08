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
    """Display strings live only in src/evaluation/band_labels.py (not duplicated in app/, src/, api/, or frontend)."""
    defining = (ROOT / "src" / "evaluation" / "band_labels.py").resolve()
    for folder, pattern in (
        (ROOT / "src", "*.py"),
        (ROOT / "app", "*.py"),
        (ROOT / "api", "*.py"),
        (ROOT / "bank-website" / "frontend" / "src", "*.ts*"),
    ):
        for fpath in folder.rglob(pattern):
            if fpath.resolve() == defining:
                continue
            src = fpath.read_text(encoding="utf-8")
            for lit in ('"unrisky"', "'unrisky'", '"needs review"', "'needs review'"):
                assert lit not in src, f"{lit} duplicated in {fpath}"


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


def test_bank_endpoints_include_risk_band_label_while_core_api_unchanged(tmp_path, monkeypatch, client):
    import sqlite3
    from api import bank

    # Core /predict schema must stay strictly unchanged (no risk_band_label key)
    pr = client.post("/predict", json={"applicant": {"ext_source_2": 0.5, "credit_income_ratio": 2.0, "days_employed": -1000}})
    assert pr.status_code == 200
    assert "risk_band_label" not in pr.json()
    assert pr.json()["risk_band"] in {"Low", "Medium", "High"}

    # Temp isolated SQLite DB for /bank/apply and /bank/credit-check
    db_file = tmp_path / "bank_test.db"
    con = sqlite3.connect(db_file)
    cols = ["pin TEXT PRIMARY KEY", "first_name TEXT", "last_name TEXT", "sk_id_curr INTEGER UNIQUE NOT NULL"] + [
        f'"{c}"'
        for c in (
            "name_contract_type", "amt_credit", "amt_income_total", "amt_annuity", "amt_goods_price",
            "name_income_type", "name_education_type", "name_family_status", "name_housing_type",
            "cnt_children", "cnt_fam_members", "flag_own_car", "flag_own_realty", "region_rating_client",
            "region_rating_client_w_city", "flag_work_phone", "flag_email", "flag_mobil",
            "flag_cont_mobile", "days_birth", "days_employed",
        )
    ]
    con.execute(f"CREATE TABLE customers ({', '.join(cols)})")
    con.commit()
    con.close()
    monkeypatch.setattr(bank, "DATABASE_URL", None)
    monkeypatch.setattr(bank, "DB_PATH", db_file)

    app_payload = {
        "pin": "AB12345",
        "first_name": "Ada",
        "last_name": "Lovelace",
        "birth_date": "1990-01-01",
        "name_contract_type": "Cash loans",
        "amt_credit": 100000,
        "term_months": 24,
        "amt_income_total": 50000,
        "name_income_type": "Working",
        "employed_years": 3,
        "name_education_type": "Higher education",
        "name_family_status": "Married",
        "name_housing_type": "House / apartment",
        "cnt_children": 0,
        "flag_own_car": "N",
        "flag_own_realty": "Y",
        "region_rating_client": 2,
        "has_work_phone": False,
        "has_mobile_phone": True,
        "has_email": True,
    }
    r_apply = client.post("/bank/apply", json=app_payload)
    assert r_apply.status_code == 200, r_apply.text
    j_apply = r_apply.json()
    assert j_apply["risk_band"] in {"Low", "Medium", "High"}
    assert j_apply["risk_band_label"] == label(j_apply["risk_band"])
    assert j_apply["band_labels"] == dict(BAND_LABELS)

    r_check = client.post("/bank/credit-check", json={"pin": "AB12345"})
    assert r_check.status_code == 200, r_check.text
    j_check = r_check.json()
    assert j_check["risk_band_label"] == label(j_check["risk_band"])
    assert j_check["band_labels"] == dict(BAND_LABELS)

