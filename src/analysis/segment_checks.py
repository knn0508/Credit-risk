"""Checks on the frozen portfolio segments (analysis only, train rows only).

1. Is the calibrated PD right inside each segment? (out-of-fold predictions)
2. Do the segments survive a different seed or sample? (adjusted Rand, Jaccard)
3. What is behind the S5 days-past-due values? (raw POS_CASH_balance)

Holdout is not opened. The saved pipeline and model bundle are only read.

CLI usage:
    python -m src.analysis.segment_checks
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from src.analysis.segments import (
    DEFAULT_BUNDLE,
    DEFAULT_CONFIG,
    DEFAULT_DB,
    _md_table,
    _read_db_meta,
    load_role_features_and_audit,
    select_candidate_columns,
)

SEGMENTS_JSON = Path("reports/segments_frozenv2.json")
PIPELINE = Path("artifacts/segments/frozenv2/pipeline.joblib")
POS_CSV = Path("data/raw/POS_CASH_balance.csv")
OUT = Path("reports/segments_checks_frozenv2")


def calibration_stats(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Observed vs expected defaults; z uses the variance implied by the predicted PDs."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    return {
        "n": int(len(y)),
        "default_rate": float(y.mean()),
        "mean_pd": float(p.mean()),
        "observed_over_expected": float(y.sum() / p.sum()),
        "z": float((y.sum() - p.sum()) / np.sqrt((p * (1 - p)).sum())),
    }


def auc_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 200, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            boots.append(roc_auc_score(y[i], p[i]))
    low, high = np.percentile(boots, [2.5, 97.5])
    return float(roc_auc_score(y, p)), float(low), float(high)


def best_jaccard(reference: np.ndarray, other: np.ndarray) -> dict[int, float]:
    """For every reference cluster, the best overlap with any cluster of the other labelling."""
    table = pd.crosstab(reference, other)
    ref_sizes = table.sum(axis=1).to_numpy()[:, None]
    other_sizes = table.sum(axis=0).to_numpy()[None, :]
    overlap = table.to_numpy()
    jaccard = overlap / (ref_sizes + other_sizes - overlap)
    return {int(c): float(v) for c, v in zip(table.index, jaccard.max(axis=1))}


def stability(Z: np.ndarray, reference: np.ndarray, k: int, n_runs: int = 5) -> list[dict]:
    """Refit KMeans with new seeds, then on 80% samples; preprocessing is held fixed."""
    runs = []
    for kind in ("new seed", "80% sample"):
        for run in range(1, n_runs + 1):
            if kind == "new seed":
                fit_rows = Z
                seed = 42 + run
            else:
                rng = np.random.default_rng(1000 + run)
                fit_rows = Z[rng.choice(len(Z), int(0.8 * len(Z)), replace=False)]
                seed = 42
            labels = KMeans(n_clusters=k, random_state=seed, n_init=5).fit(fit_rows).predict(Z)
            runs.append(
                {
                    "kind": kind,
                    "run": run,
                    "ari": float(adjusted_rand_score(reference, labels)),
                    "jaccard": best_jaccard(reference, labels),
                }
            )
            print(f"stability: {kind} {run} ARI={runs[-1]['ari']:.3f}", flush=True)
    return runs


def s5_pos_check(ids: pd.DataFrame, pos_csv: Path = POS_CSV) -> dict:
    """Look at the raw POS rows behind the past-due features for the S5 applicants."""
    con = duckdb.connect()
    con.register("s5", ids)  # columns: sk_id_curr, target
    con.execute(
        f"""CREATE TABLE r AS
        SELECT p.SK_ID_CURR AS id, p.SK_ID_PREV AS prev, p.MONTHS_BALANCE AS m,
               p.SK_DPD AS dpd, p.SK_DPD_DEF AS dpdd, p.NAME_CONTRACT_STATUS AS status,
               p.CNT_INSTALMENT_FUTURE AS future
        FROM read_csv_auto('{pos_csv.as_posix()}') p JOIN s5 ON p.SK_ID_CURR = s5.sk_id_curr
        WHERE p.MONTHS_BALANCE <= 0"""
    )
    late = "m >= -6 AND dpd > 0"
    status = con.execute(
        f"""SELECT status, COUNT(*) AS rows, median(dpd) AS median_dpd, median(dpdd) AS median_dpd_def,
                   median(future) AS median_future_instalments
            FROM r WHERE {late} GROUP BY status ORDER BY rows DESC"""
    ).fetchdf()
    per_client = con.execute(
        f"""SELECT s5.sk_id_curr, s5.target,
                   COUNT(DISTINCT prev) FILTER (WHERE {late}) AS late_contracts,
                   MAX(dpd) FILTER (WHERE m >= -6) AS max_dpd,
                   MAX(dpdd) FILTER (WHERE m >= -6) AS max_dpd_def
            FROM s5 LEFT JOIN r ON r.id = s5.sk_id_curr
            GROUP BY s5.sk_id_curr, s5.target"""
    ).fetchdf()
    con.close()

    groups = {
        "No past due in last 6 months": per_client.max_dpd.fillna(0) == 0,
        "Past due, but 0 days after small-debt tolerance": (per_client.max_dpd > 0) & (per_client.max_dpd_def == 0),
        "1-90 days after tolerance": per_client.max_dpd_def.between(1, 90),
        "Over 90 days after tolerance": per_client.max_dpd_def > 90,
    }
    return {
        "n": int(len(per_client)),
        "late_rows_by_status": status.to_dict("records"),
        "by_severity": [
            {
                "group": name,
                "n": int(mask.sum()),
                "default_rate": float(per_client.target[mask].mean()) if mask.any() else None,
            }
            for name, mask in groups.items()
        ],
        "median_max_dpd": float(per_client.max_dpd.median()),
        "share_one_late_contract": float((per_client.late_contracts == 1).mean()),
    }


def _findings(result: dict) -> list[str]:
    runs, s5 = result["stability"], result["s5"]
    gaps = [s["segment"] for s in result["calibration"] if abs(s["z"]) > 2.64]
    stable = [
        s["segment"]
        for s in result["calibration"]
        if all(
            np.median([r["jaccard_by_segment"][s["segment"]] for r in runs if r["kind"] == kind]) >= 0.75
            for kind in ("new seed", "80% sample")
        )
    ]
    tolerated = s5["by_severity"][1]["n"] / s5["n"]
    return [
        f"- Segments with a real PD gap: {', '.join(gaps) or 'none'}.",
        "- Segments stable under both a new seed and an 80% sample (median Jaccard 0.75+): "
        f"{', '.join(stable) or 'none'}.",
        f"- {tolerated:.0%} of S5 applicants are past due on paper but show 0 days once low-amount debts are ignored.",
    ]


def render(result: dict) -> str:
    cal_rows = [
        [
            s["segment"], f"{s['n']:,}", f"{s['default_rate']:.2%}", f"{s['mean_pd']:.2%}",
            f"{s['observed_over_expected']:.2f}", f"{s['z']:+.2f}",
            f"{s['auc']:.3f} ({s['auc_low']:.3f}-{s['auc_high']:.3f})",
        ]
        for s in result["calibration"]
    ]
    runs = result["stability"]
    seg_ids = [s["segment"] for s in result["calibration"]]
    stab_rows = []
    for kind in ("new seed", "80% sample"):
        group = [r for r in runs if r["kind"] == kind]
        for seg in seg_ids:
            values = [r["jaccard_by_segment"][seg] for r in group]
            stab_rows.append([kind, seg, f"{np.median(values):.2f}", f"{min(values):.2f}"])
    ari_rows = [
        [kind, f"{np.median(v):.3f}", f"{min(v):.3f}", f"{max(v):.3f}"]
        for kind in ("new seed", "80% sample")
        for v in [[r["ari"] for r in runs if r["kind"] == kind]]
    ]
    s5 = result["s5"]
    return "\n".join(
        [
            "# Segment checks - `frozenv2`",
            "",
            "Train rows only (`v_train`); holdout not opened. Saved segment pipeline and model bundle read-only. "
            "Segments describe; the calibrated PD decides.",
            "",
            "## Findings",
            "",
            *_findings(result),
            "",
            "## 1. Calibrated PD inside each segment (out-of-fold predictions)",
            "",
            _md_table(
                ["Segment", "n", "Default rate", "Mean cal. PD", "Observed / expected", "z", "ROC-AUC (95% CI)"],
                cal_rows,
            ),
            "",
            "With 6 segments tested, |z| above 2.64 is treated as a real gap (Bonferroni, 5%). "
            "The calibrator was fitted on these out-of-fold predictions, so the overall fit is optimistic; "
            "differences between segments are the point of this table.",
            "",
            "## 2. Stability of the 6 segments",
            "",
            "Adjusted Rand index against the saved labels (1 = identical, 0 = random):",
            "",
            _md_table(["Refit", "Median", "Min", "Max"], ari_rows),
            "",
            "Best Jaccard overlap per segment (common reading: 0.75+ stable, below 0.6 not reliable):",
            "",
            _md_table(["Refit", "Segment", "Median", "Min"], stab_rows),
            "",
            "Preprocessing was held fixed; 5 runs of each kind.",
            "",
            "## 3. S5 past-due values",
            "",
            f"Train S5 applicants: {s5['n']:,}. Median of each applicant's maximum POS days past due in the last "
            f"6 months: {s5['median_max_dpd']:,.0f}. Share with exactly one late contract: "
            f"{s5['share_one_late_contract']:.1%}.",
            "",
            "Late monthly rows (last 6 months) by contract status:",
            "",
            _md_table(
                ["Status", "Rows", "Median SK_DPD", "Median SK_DPD_DEF", "Median future instalments"],
                [list(r.values()) for r in s5["late_rows_by_status"]],
            ),
            "",
            "Applicants by severity (`SK_DPD_DEF` ignores low-amount debts):",
            "",
            _md_table(
                ["Group", "n", "Default rate"],
                [
                    [g["group"], g["n"], "-" if g["default_rate"] is None else f"{g['default_rate']:.2%}"]
                    for g in s5["by_severity"]
                ],
            ),
            "",
        ]
    )


def main() -> int:
    meta = _read_db_meta(DEFAULT_DB)
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    cols = select_candidate_columns(meta["dtypes_train"], cfg.get("excluded_drift_prefixes") or ())
    X, audit = load_role_features_and_audit(DEFAULT_DB, "train", cols)

    pipe = joblib.load(PIPELINE)
    Z = np.asarray(pipe[:-1].transform(X), dtype="float64")
    labels = pipe.named_steps["kmeans"].predict(Z)
    del X

    published = json.loads(SEGMENTS_JSON.read_text(encoding="utf-8"))["holdout_summary"]["segments"]
    names = {s["kmeans_cluster_index"]: s["segment_id"] for s in published}
    segment = np.array([names[c] for c in labels])

    oof = pd.read_parquet(DEFAULT_BUNDLE / "oof_predictions.parquet")
    rows = audit[["sk_id_curr", "target"]].merge(
        oof[["sk_id_curr", "p_raw"]], on="sk_id_curr", how="left", validate="1:1"
    )
    assert len(rows) == len(audit) and rows.p_raw.notna().all()
    p = np.asarray(joblib.load(DEFAULT_BUNDLE / "calibrator.joblib").predict(rows.p_raw.to_numpy()), dtype=float)
    y = rows.target.to_numpy(dtype=int)

    calibration = []
    for seg in sorted(set(segment)):
        mask = segment == seg
        auc, low, high = auc_ci(y[mask], p[mask])
        calibration.append(
            {"segment": seg, **calibration_stats(y[mask], p[mask]), "auc": auc, "auc_low": low, "auc_high": high}
        )
        print(f"calibration: {seg} done", flush=True)

    s5 = s5_pos_check(rows.loc[segment == "S5", ["sk_id_curr", "target"]])

    runs = stability(Z, labels, k=pipe.named_steps["kmeans"].n_clusters)
    for r in runs:
        r["jaccard_by_segment"] = {names[c]: v for c, v in r.pop("jaccard").items()}

    result = {"calibration": calibration, "stability": runs, "s5": s5}
    OUT.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    OUT.with_suffix(".md").write_text(render(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
