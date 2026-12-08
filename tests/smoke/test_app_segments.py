"""Streamlit AppTest smoke tests for the read-only 'Portfolio Segments' page."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
from streamlit.testing.v1 import AppTest

from src.evaluation.band_labels import BAND_LABELS

ROOT = Path(__file__).resolve().parents[2]
APP = str(ROOT / "app" / "streamlit_app.py")


def _forbid_api_calls(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("Portfolio Segments page must not make HTTP/API calls")

    monkeypatch.setattr(httpx, "request", fail)


def _synthetic_segments_json(path: Path) -> Path:
    payload = {
        "metadata": {
            "tag": "synthetic",
            "data_version": "v2-synth",
            "db_path": "data/credit.duckdb",
            "bundle_version": "xgb-synth",
            "low_max": 0.026554,
            "medium_max": 0.194462,
            "band_labels": dict(BAND_LABELS),
            "seed": 42,
            "chosen_k": 2,
            "chosen_silhouette_20k": 0.1123,
            "git_sha": "deadbee",
            "governance_rule": "segments describe; the calibrated PD decides",
        },
        "k_selection": {"candidates": [], "chosen_k": 2, "reason": "synthetic"},
        "fold0_comparison": [
            {
                "method": "Cluster-only KMeans (k=2, train-fold empirical rate)",
                "k": 2,
                "n_val": 100,
                "roc_auc": 0.51,
                "roc_auc_binary_risky_unrisky": 0.51,
                "pr_auc": 0.09,
                "reference_roc_auc": 0.504,
            },
            {
                "method": "Supervised production model (XGBoost OOF on fold 0)",
                "k": None,
                "n_val": 100,
                "roc_auc": 0.79,
                "roc_auc_binary_risky_unrisky": None,
                "pr_auc": 0.28,
                "reference_roc_auc": 0.795,
            },
        ],
        "holdout_summary": {
            "n_rows": 200,
            "base_default_rate": 0.08,
            "mean_calibrated_pd": 0.081,
            "population_band_shares": {"Low": 0.30, "Medium": 0.60, "High": 0.10},
            "population_shares": {
                "age_group": {"<30": 0.20, "30-39": 0.30, "40-49": 0.25, "50-59": 0.15, "60+": 0.10},
                "region_rating_client": {"Region 1": 0.10, "Region 2": 0.75, "Region 3": 0.15},
                "code_gender": {"F": 0.66, "M": 0.34},
            },
            "segments": [
                {
                    "segment_id": "S1",
                    "kmeans_cluster_index": 0,
                    "persona": "Segment S1: Repeat borrowers with high external scores",
                    "n": 120,
                    "share": 0.60,
                    "default_rate": 0.05,
                    "mean_calibrated_pd": 0.052,
                    "calib_gap": 0.002,
                    "band_shares": {"Low": 0.45, "Medium": 0.50, "High": 0.05},
                    "band_label_shares": {BAND_LABELS["Low"]: 0.45, BAND_LABELS["Medium"]: 0.50, BAND_LABELS["High"]: 0.05},
                    "top_features": [
                        {
                            "feature": "ext_source_2",
                            "display_name": "External score 2",
                            "smd": 0.85,
                            "segment_median": 0.65,
                            "population_median": 0.51,
                            "description": "Higher external score 2 (median 0.65 vs 0.51, SMD +0.85)",
                        }
                    ],
                    "age_mix": {"<30": 0.10, "30-39": 0.30, "40-49": 0.30, "50-59": 0.20, "60+": 0.10},
                    "region_mix": {"Region 1": 0.12, "Region 2": 0.76, "Region 3": 0.12},
                    "gender_mix_audit_only": {"F": 0.68, "M": 0.32},
                },
                {
                    "segment_id": "S2",
                    "kmeans_cluster_index": 1,
                    "persona": "Segment S2: Younger thin-file applicants",
                    "n": 80,
                    "share": 0.40,
                    "default_rate": 0.125,
                    "mean_calibrated_pd": 0.124,
                    "calib_gap": -0.001,
                    "band_shares": {"Low": 0.08, "Medium": 0.75, "High": 0.17},
                    "band_label_shares": {BAND_LABELS["Low"]: 0.08, BAND_LABELS["Medium"]: 0.75, BAND_LABELS["High"]: 0.17},
                    "top_features": [
                        {
                            "feature": "days_birth",
                            "display_name": "Age (days)",
                            "smd": 1.10,
                            "segment_median": -9500.0,
                            "population_median": -15500.0,
                            "description": "Younger applicants (median 26.0 vs 42.4 yrs, SMD +1.10)",
                        }
                    ],
                    "age_mix": {"<30": 0.45, "30-39": 0.30, "40-49": 0.15, "50-59": 0.05, "60+": 0.05},
                    "region_mix": {"Region 1": 0.07, "Region 2": 0.73, "Region 3": 0.20},
                    "gender_mix_audit_only": {"F": 0.63, "M": 0.37},
                },
            ],
            "proxy_dominance_flags": [
                {
                    "segment_id": "S2",
                    "persona": "Segment S2: Younger thin-file applicants",
                    "attribute": "age_group",
                    "group": "<30",
                    "segment_share": 0.45,
                    "population_share": 0.20,
                    "ratio_vs_population": 2.25,
                }
            ],
            "proxy_ratio_threshold": 2.0,
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_portfolio_segments_page_reads_json_without_api(tmp_path, monkeypatch, client):
    p = _synthetic_segments_json(tmp_path / "segments_test.json")
    monkeypatch.setenv("SEGMENTS_REPORT_JSON", str(p))

    def fake(method, url, **kw):
        path = url.replace("http://localhost:8000", "")
        r = client.request(method, path, json=kw.get("json"))
        return httpx.Response(r.status_code, json=r.json(), request=httpx.Request(method, url))

    monkeypatch.setattr(httpx, "request", fake)
    at = AppTest.from_file(APP, default_timeout=30).run()

    # Once switching to Portfolio Segments, forbid any API calls to prove read-only behavior
    _forbid_api_calls(monkeypatch)
    at.sidebar.radio[0].set_value("Portfolio Segments").run()
    assert not at.exception

    # Check governance rule, disclaimer, and display labels
    all_captions = " ".join(c.value for c in at.caption)
    assert "segments describe; the calibrated PD decides" in all_captions
    for lbl in BAND_LABELS.values():
        assert lbl in all_captions

    # Select second segment and verify proxy warning & metrics update
    at.selectbox(key="segment_persona_select").set_value("Segment S2: Younger thin-file applicants").run()
    assert not at.exception
    assert any(">2x" in w.value for w in at.warning)
    assert any("Yalnız demo/prototip" in i.value for i in at.info)


def test_portfolio_segments_missing_file_graceful(tmp_path, monkeypatch, client):
    monkeypatch.setenv("SEGMENTS_REPORT_JSON", str(tmp_path / "missing.json"))

    def fake(method, url, **kw):
        path = url.replace("http://localhost:8000", "")
        r = client.request(method, path, json=kw.get("json"))
        return httpx.Response(r.status_code, json=r.json(), request=httpx.Request(method, url))

    monkeypatch.setattr(httpx, "request", fake)
    at = AppTest.from_file(APP, default_timeout=20).run()
    _forbid_api_calls(monkeypatch)
    at.sidebar.radio[0].set_value("Portfolio Segments").run()
    assert not at.exception
    assert any("python -m src.analysis.segments" in i.value for i in at.info)


def test_portfolio_segments_real_report_if_present(monkeypatch, client):
    real_json = ROOT / "reports" / "segments_frozenv2.json"
    if not real_json.is_file():
        return
    monkeypatch.delenv("SEGMENTS_REPORT_JSON", raising=False)

    def fake(method, url, **kw):
        path = url.replace("http://localhost:8000", "")
        r = client.request(method, path, json=kw.get("json"))
        return httpx.Response(r.status_code, json=r.json(), request=httpx.Request(method, url))

    monkeypatch.setattr(httpx, "request", fake)
    at = AppTest.from_file(APP, default_timeout=30).run()
    _forbid_api_calls(monkeypatch)
    at.sidebar.radio[0].set_value("Portfolio Segments").run()
    assert not at.exception
    assert len(at.dataframe[0].value) == 6

