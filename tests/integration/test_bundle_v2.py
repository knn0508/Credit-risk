"""Yeni bundle xgb-frozenv2-20261202-c0b4bb4 (validated, ALLOW_DEV): API + bank demo (TEMP DB kopyası). Bundle yoxdursa skip."""
import importlib.util
import json
import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import bank, no_history, service
from api.bundle import BundleError, load_bundle
from api.main import create_app

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "artifacts" / "models" / "xgb-frozenv2-20261202-c0b4bb4"
DUCK = ROOT / "data" / "credit.duckdb"
BANK = ROOT / "bank-website" / "db" / "bank.db"
PREFIX = ("w_", "trend_", "prevst_", "bureauac_")
pytestmark = pytest.mark.skipif(not (V2 / "metadata.json").exists(), reason="v2 bundle artifacts-də yoxdur")


@pytest.fixture(scope="module")
def b():
    return load_bundle(V2, allow_dev=True)


@pytest.fixture(scope="module")
def client(b):
    return TestClient(create_app(b))


def _rows(n=3):
    bg = pd.read_parquet(V2 / "background.parquet").head(n)
    return [{k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in r.items()}
            for r in bg.to_dict("records")]


def test_status_gate():
    """approved -> DEV-siz yüklənir; validated -> ALLOW_DEV tələb edir (2026-12-02-də approved edildi)."""
    status = json.load(open(f"{V2}/metadata.json"))["validation_status"]
    if status == "approved":
        assert load_bundle(V2).metadata["validation_status"] == "approved"
    else:
        with pytest.raises(BundleError, match="təsdiqsiz"):
            load_bundle(V2)


def test_model_info(client):
    j = client.get("/model-info").json()
    assert j["feature_count"] == 354 and j["ensemble"] is None
    assert sum(f.startswith(PREFIX) for f in j["feature_names"]) == 114
    assert j["metrics"]["roc_auc"] > 0.78


def test_predict_batch_and_v2_columns_used(client, b):
    rows = _rows(3)
    r = client.post("/predict", json={"applicant": rows[0]})
    assert r.status_code == 200 and r.json()["calibrated"] is True
    j = client.post("/predict/batch", json={"applicants": rows}).json()
    assert j["summary"] == {"total": 3, "ok": 3, "failed": 0}
    # v2 sütunları sorğudan modelə çatır (data-driven, feature_names.json)
    X, w = service.to_frame(b, [rows[0]])
    v2 = [c for c in b.feature_names if c.startswith(PREFIX)]
    assert X[v2].iloc[0].notna().sum() == pd.Series({c: rows[0][c] for c in v2}).notna().sum()
    assert not any("çatışmayan" in x for x in w[0])


def test_explain_has_display_names_for_v2(client):
    from src.explainability.shap_explainer import load_display_names
    dn = load_display_names()
    assert all(c in dn for c in json.loads((V2 / "feature_names.json").read_text()) if c.startswith(PREFIX))
    r = client.post("/explain", json={"applicant": _rows(1)[0]}, params={"top_n": 10})
    assert r.status_code == 200, r.text
    f = r.json()["explanation"]["top_positive_factors"] + r.json()["explanation"]["top_negative_factors"]
    assert f and all(x["display_name"] for x in f)


def test_no_history_defaults_semantics():
    d = json.loads((ROOT / "api" / "no_history_defaults.json").read_text())
    assert not d["inconsistent"] and "prevst_approved_cnt" in d["zero"] and "prevst_approved_share" in d["null"]
    assert all(any(k in c for k in ("_cnt", "_count", "_nunique", "_has_history")) for c in d["zero"])
    names = json.loads((V2 / "feature_names.json").read_text())
    dv = no_history.defaults(names)
    assert dv["previous_application_has_history"] == 0 and "w_inst_3m_late_rate" not in dv


@pytest.fixture
def bank_db(tmp_path, monkeypatch):
    if not (DUCK.exists() and BANK.exists()):
        pytest.skip("credit.duckdb / bank.db yoxdur")
    spec = importlib.util.spec_from_file_location("add_v2", ROOT / "bank-website" / "db" / "add_v2_columns.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "bank_v2.db"
    res = mod.migrate(BANK, out)
    if res["v2_columns_added"]:  # miqrasiya olunmamış DB
        assert res["dataset_rows"] == res["matched"]
    else:  # bank.db artıq miqrasiya olunub (2026-12-02): v2 sütunları dataset müştərilərində dolu olmalıdır
        con = sqlite3.connect(out)
        assert con.execute("SELECT count(*) FROM customers WHERE w_inst_3m_cnt IS NOT NULL").fetchone()[0] == res["dataset_rows"]
        con.close()
    monkeypatch.setattr(bank, "DATABASE_URL", None)
    monkeypatch.setattr(bank, "DB_PATH", out)
    return out


def test_bank_credit_check_and_apply_on_temp_copy(client, bank_db):
    con = sqlite3.connect(bank_db)
    pin = con.execute("SELECT pin FROM customers WHERE prevst_approved_cnt IS NOT NULL LIMIT 1").fetchone()[0]
    con.close()
    r = client.post("/bank/credit-check", json={"pin": pin})
    assert r.status_code == 200, r.text
    assert r.json()["model_version"] == "xgb-frozenv2-20261202-c0b4bb4" and r.json()["data_coverage"] > 0.5
    app = {"pin": "ZZ99Z9Z", "first_name": "T", "last_name": "T", "birth_date": "1990-01-01",
           "name_contract_type": "Cash loans", "amt_credit": 100000, "term_months": 24, "amt_income_total": 50000,
           "name_income_type": "Working", "employed_years": 3, "name_education_type": "Higher education",
           "name_family_status": "Married", "name_housing_type": "House / apartment", "cnt_children": 0,
           "flag_own_car": "N", "flag_own_realty": "Y", "region_rating_client": 2, "has_work_phone": False,
           "has_mobile_phone": True, "has_email": True}
    r = client.post("/bank/apply", json=app)
    assert r.status_code == 200, r.text
    assert r.json()["risk_band"] in {"Low", "Medium", "High"}
    r2 = client.post("/bank/credit-check", json={"pin": "ZZ99Z9Z"})  # eyni qayda PIN ilə yenidən yoxlamada
    assert r2.json()["prediction_probability"] == pytest.approx(r.json()["prediction_probability"])
    assert sqlite3.connect(BANK).execute("SELECT count(*) FROM customers WHERE pin='ZZ99Z9Z'").fetchone()[0] == 0
