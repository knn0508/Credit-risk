"""Segment mix drift monitor: needs no default labels.

Assigns a new batch to the frozen segments and compares the mix with the training mix.
Only aggregate counts are written; no applicant-level data leaves this module.

CLI usage (exit code 2 when the status is "alert"):
    python -m src.analysis.segment_drift                       # unlabeled application_test
    python -m src.analysis.segment_drift --batch new.parquet   # same prepared columns as training
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import duckdb
import joblib
import numpy as np
import pandas as pd

from src.analysis.segments import DEFAULT_DB, _md_table
from src.data.drift import psi_categorical

PIPELINE = Path("artifacts/segments/frozenv2/pipeline.joblib")
SEGMENTS_JSON = Path("reports/segments_frozenv2.json")
BASELINE_JSON = Path("reports/segments_checks_frozenv2.json")  # train rows per segment
REPORTS_DIR = Path("reports")

PSI_WATCH, PSI_ALERT = 0.10, 0.25  # same rule of thumb as src/data/drift.py
RELATIVE_CHANGE = 0.25  # a segment share moving by a quarter or more ...
Z_LIMIT = 2.64  # ... and by more than chance (6 segments, Bonferroni 5%)
MISSING_GAP = 0.10  # extra share of empty cells that makes assignments doubtful


def compare_mix(baseline: dict[str, int], batch: dict[str, int]) -> dict:
    """PSI over the whole mix, plus a per-segment test so small segments are not hidden."""
    ids = sorted(baseline)
    base = np.array([baseline[s] for s in ids], dtype=float)
    new = np.array([batch.get(s, 0) for s in ids], dtype=float)
    p, q = base / base.sum(), new / new.sum()
    psi = psi_categorical(
        pd.Series(np.repeat(ids, base.astype(int))), pd.Series(np.repeat(ids, new.astype(int)))
    )
    pooled = (base + new) / (base.sum() + new.sum())
    se = np.sqrt(pooled * (1 - pooled) * (1 / base.sum() + 1 / new.sum()))
    z = np.divide(q - p, se, out=np.zeros_like(se), where=se > 0)

    segments = [
        {
            "segment": s,
            "baseline_share": float(p[i]),
            "batch_share": float(q[i]),
            "batch_n": int(new[i]),
            "relative_change": float(q[i] / p[i] - 1),
            "z": float(z[i]),
            "flagged": bool(abs(q[i] / p[i] - 1) >= RELATIVE_CHANGE and abs(z[i]) > Z_LIMIT),
        }
        for i, s in enumerate(ids)
    ]
    if psi >= PSI_ALERT:
        status = "alert"
    elif psi >= PSI_WATCH or any(s["flagged"] for s in segments):
        status = "watch"
    else:
        status = "stable"
    return {"status": status, "psi": float(psi), "segments": segments}


def render(result: dict) -> str:
    rows = [
        [
            s["segment"], f"{s['baseline_share']:.2%}", f"{s['batch_share']:.2%}", f"{s['batch_n']:,}",
            f"{s['relative_change']:+.0%}", "yes" if s["flagged"] else "",
        ]
        for s in result["segments"]
    ]
    lines = [
        f"# Segment drift - `{result['batch_name']}`",
        "",
        f"**Status: {result['status'].upper()}** · PSI {result['psi']:.4f} · batch rows {result['batch_rows']:,}",
        "",
        _md_table(["Segment", "Training share", "Batch share", "Batch n", "Relative change", "Flag"], rows),
        "",
        f"Rules: PSI {PSI_WATCH} watch, {PSI_ALERT} alert. A segment is flagged when its share moves by "
        f"{RELATIVE_CHANGE:.0%} or more and by more than chance.",
        "",
        f"Empty input cells: batch {result['batch_missing']:.1%}, training {result['train_missing']:.1%}.",
    ]
    if result["batch_missing"] - result["train_missing"] > MISSING_GAP:
        lines.append("**Warning:** the batch is much emptier than training data; segment assignments are doubtful.")
    lines += [
        "",
        "A shift means the kind of applications changed. It does not show that the model got worse, "
        "and it never changes a decision on any application.",
        "",
    ]
    return "\n".join(lines)


def load_batch(batch: Path | None, columns: Sequence[str]) -> pd.DataFrame:
    """Read only the pipeline's input columns (default: unlabeled application_test)."""
    con = duckdb.connect(str(DEFAULT_DB), read_only=True) if batch is None else duckdb.connect()
    if batch is None:
        source = "application_test"
    else:
        reader = "read_parquet" if batch.suffix == ".parquet" else "read_csv_auto"
        source = f"{reader}('{batch.as_posix()}')"
    try:
        quoted = ", ".join(f'"{c}"' for c in columns)
        df = con.execute(f"SELECT {quoted} FROM {source}").fetchdf()
    finally:
        con.close()
    df.columns = [c.lower() for c in df.columns]
    return df


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare a new batch's segment mix with the training mix.")
    ap.add_argument("--batch", type=Path, help="parquet or csv with the training feature columns")
    ap.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    args = ap.parse_args(argv)
    name = args.batch.stem if args.batch else "application_test"

    pipe = joblib.load(PIPELINE)
    null_filter = pipe.named_steps["null_filter"]
    X = load_batch(args.batch, list(null_filter.feature_names_in_))
    if X.empty:
        raise SystemExit("batch has no rows")

    published = json.loads(SEGMENTS_JSON.read_text(encoding="utf-8"))["holdout_summary"]["segments"]
    names = {s["kmeans_cluster_index"]: s["segment_id"] for s in published}
    batch_counts = pd.Series(pipe.predict(X)).map(names).value_counts().to_dict()
    baseline = {s["segment"]: s["n"] for s in json.loads(BASELINE_JSON.read_text(encoding="utf-8"))["calibration"]}

    kept = null_filter.kept_columns_
    result = {
        "batch_name": name,
        "batch_rows": int(len(X)),
        "batch_missing": float(X[kept].isna().to_numpy().mean()),
        "train_missing": float(np.mean([null_filter.null_rates_[c] for c in kept])),
        **compare_mix(baseline, batch_counts),
    }
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    out = args.reports_dir / f"segment_drift_{name}"
    out.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    out.with_suffix(".md").write_text(render(result), encoding="utf-8")
    print(f"{result['status']} psi={result['psi']:.4f} -> {out.with_suffix('.md')}")
    return 2 if result["status"] == "alert" else 0


if __name__ == "__main__":
    raise SystemExit(main())
