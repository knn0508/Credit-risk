"""Read-only Streamlit view for Portfolio segments (reads reports/segments_*.json only).

No model fitting, no DuckDB queries, and no API endpoints are called here.
Segments describe applicant profiles; the calibrated PD decides risk bands.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.evaluation.band_labels import BAND_LABELS, label as band_label
from src.evaluation.risk_bands import HIGH, LOW, MEDIUM

DEFAULT_SEGMENTS_JSON = Path(__file__).resolve().parents[1] / "reports" / "segments_frozenv2.json"


@st.cache_data
def _read_report_json(path_str: str, mtime_ns: int) -> dict[str, Any]:
    del mtime_ns  # cache key invalidator when report file updates on disk
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def load_segments_payload() -> dict[str, Any] | None:
    target = Path(os.environ.get("SEGMENTS_REPORT_JSON", str(DEFAULT_SEGMENTS_JSON)))
    if not target.is_file():
        return None
    return _read_report_json(str(target), target.stat().st_mtime_ns)


def render_portfolio_segments(disclaimer: str) -> None:
    """Render read-only portfolio segmentation overview, top features, and proxy audit."""
    payload = load_segments_payload()
    if payload is None:
        st.info(
            "Segment hesabatı tapılmadı (`reports/segments_frozenv2.json`). "
            "Yaratmaq üçün CLI əmrini işlədin: `python -m src.analysis.segments`."
        )
        st.caption(disclaimer)
        return

    meta = payload["metadata"]
    holdout = payload["holdout_summary"]
    low_lbl = band_label(LOW)
    med_lbl = band_label(MEDIUM)
    high_lbl = band_label(HIGH)

    st.caption(
        f"**Idarəetmə qaydası:** {meta['governance_rule']}. "
        f"Klasterlər risk qərarında iştirak etmir; risk etiketləri (`{LOW}` → {low_lbl}, "
        f"`{MEDIUM}` → {med_lbl}, `{HIGH}` → {high_lbl}) yalnız kalibrasiya olunmuş PD-dən gəlir. "
        f"'{BAND_LABELS[MEDIUM]}' mütəxəssis baxışı üçündür, avtomatik rədd deyil."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Seçilmiş k (KMeans)", str(meta["chosen_k"]), border=True)
    c2.metric("20k train silhouette", f"{meta['chosen_silhouette_20k']:.4f}", border=True)
    c3.metric("Holdout sətir sayı", f"{holdout['n_rows']:,}", border=True)
    c4.metric("Holdout defolt / orta PD", f"{holdout['base_default_rate']:.2%} / {holdout['mean_calibrated_pd']:.2%}", border=True)

    st.subheader("Seqment icmalı (holdout, yalnız təsviri)")
    overview_rows = [
        {
            "Seqment": s["persona"],
            "Holdout n": s["n"],
            "Portfel payı (%)": round(s["share"] * 100, 2),
            "Defolt (%)": round(s["default_rate"] * 100, 2),
            "Orta kal. PD (%)": round(s["mean_calibrated_pd"] * 100, 2),
            f"{low_lbl} ({LOW}) %": round(s["band_shares"][LOW] * 100, 1),
            f"{med_lbl} ({MEDIUM}) %": round(s["band_shares"][MEDIUM] * 100, 1),
            f"{high_lbl} ({HIGH}) %": round(s["band_shares"][HIGH] * 100, 1),
        }
        for s in holdout["segments"]
    ]
    overview_df = pd.DataFrame(overview_rows)
    st.dataframe(overview_df, hide_index=True, key="segments_overview_table")

    chart_df = pd.DataFrame(
        [
            {
                "segment": s["segment_id"],
                low_lbl: round(s["band_shares"][LOW] * 100, 1),
                med_lbl: round(s["band_shares"][MEDIUM] * 100, 1),
                high_lbl: round(s["band_shares"][HIGH] * 100, 1),
            }
            for s in holdout["segments"]
        ]
    ).set_index("segment")
    st.bar_chart(chart_df)

    st.subheader("Seqment profili və fərqləndirici göstəricilər")
    personas = [s["persona"] for s in holdout["segments"]]
    selected_persona = st.selectbox("Seqment seçin", personas, key="segment_persona_select")
    seg = next(s for s in holdout["segments"] if s["persona"] == selected_persona)

    with st.container(border=True):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Portfel payı", f"{seg['share']:.2%} (n={seg['n']:,})")
        m2.metric(f"{low_lbl} ({LOW})", f"{seg['band_shares'][LOW]:.1%}")
        m3.metric(f"{med_lbl} ({MEDIUM})", f"{seg['band_shares'][MEDIUM]:.1%}")
        m4.metric(f"{high_lbl} ({HIGH})", f"{seg['band_shares'][HIGH]:.1%}")

        feat_df = pd.DataFrame(
            [
                {
                    "Biznes izahı": tf["description"],
                    "Göstərici": tf["display_name"],
                    "SMD (vs populyasiya)": tf["smd"],
                    "Seqment medianı": tf["segment_median"],
                    "Populyasiya medianı": tf["population_median"],
                }
                for tf in seg["top_features"]
            ]
        )
        st.dataframe(feat_df, hide_index=True, key="segment_top_features_table")
        st.caption(
            f"{disclaimer} ('{BAND_LABELS[MEDIUM]}' insan baxışı tələb edir, avtomatik rədd deyil.)"
        )

    st.subheader("Klaster-yalnız vs nəzarətli model müqayisəsi (validation fold 0)")
    cmp_df = pd.DataFrame(
        [
            {
                "Metod (fold 0)": r["method"],
                "n": r["n_val"],
                "ROC-AUC": r["roc_auc"],
                "PR-AUC": r["pr_auc"],
                "Referans ROC-AUC": r["reference_roc_auc"],
            }
            for r in payload["fold0_comparison"]
        ]
    )
    st.dataframe(cmp_df, hide_index=True, key="segments_fold0_table")

    st.subheader("Demoqrafik və proksi-qərəz auditi (statistik audit, ədalətlilik sübutu deyil)")
    age_cols = ["<30", "30-39", "40-49", "50-59", "60+"]
    audit_rows = [
        {
            "Qrup / Seqment": "Holdout populyasiya",
            **{g: round(holdout["population_shares"]["age_group"].get(g, 0.0) * 100, 1) for g in age_cols},
            **{
                g: round(holdout["population_shares"]["region_rating_client"].get(g, 0.0) * 100, 1)
                for g in sorted(holdout["population_shares"]["region_rating_client"])
            },
            "F % (audit)": round(holdout["population_shares"]["code_gender"].get("F", 0.0) * 100, 1),
            "M % (audit)": round(holdout["population_shares"]["code_gender"].get("M", 0.0) * 100, 1),
        }
    ]
    for s in holdout["segments"]:
        audit_rows.append(
            {
                "Qrup / Seqment": s["segment_id"],
                **{g: round(s["age_mix"].get(g, 0.0) * 100, 1) for g in age_cols},
                **{
                    g: round(s["region_mix"].get(g, 0.0) * 100, 1)
                    for g in sorted(holdout["population_shares"]["region_rating_client"])
                },
                "F % (audit)": round(s["gender_mix_audit_only"].get("F", 0.0) * 100, 1),
                "M % (audit)": round(s["gender_mix_audit_only"].get("M", 0.0) * 100, 1),
            }
        )
    st.dataframe(pd.DataFrame(audit_rows), hide_index=True, key="segments_audit_table")

    flags = holdout.get("proxy_dominance_flags") or []
    if flags:
        st.warning(
            f"{len(flags)} seqment-altqrup xanasında pay populyasiya payından >2x yüksəkdir. "
            "Seqment üzvlüyü qərar üçün istifadə edilə bilməz."
        )
        st.dataframe(pd.DataFrame(flags), hide_index=True, key="segments_proxy_flags_table")
    else:
        st.caption(
            "Heç bir əsas demoqrafik altqrup (>0.5% populyasiya payı) >2.0x həddini aşmayıb; "
            "yaş üzrə High-band fərqi (14.1 → 15.0 pp) açıq idarəetmə riski olaraq qalır. Ədalətlilik iddia edilmir."
        )

    st.caption(
        f"Mənbə: `{meta['db_path']}` (`{meta['data_version']}`) · Bundle: `{meta['bundle_version']}` · "
        f"Seed: `{meta['seed']}` · Commit: `{meta['git_sha']}` · {disclaimer}"
    )
