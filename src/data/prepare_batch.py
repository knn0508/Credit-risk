"""Turn raw tables for a batch of new applications into the prepared columns used in training.

Uses the same cleaning, aggregation and join code as src.data.build and src.data.build_v2.
TARGET is dropped if present. History must be as of each application date, as in the Home Credit tables.

Usage:
    python -m src.data.prepare_batch --raw new_batch/ --out data/interim/batch.parquet
`new_batch/` holds application.csv plus the six history tables (a table with no rows keeps its header).
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.data import aggregate_v2 as A2
from src.data.build import attach_history, clean_application
from src.data.build_v2 import attach_all

# bureau comes before bureau_balance: the latter is filtered by the former's SK_ID_BUREAU.
HISTORY = {
    "bureau": "SK_ID_CURR",
    "bureau_balance": "SK_ID_BUREAU",
    "previous_application": "SK_ID_CURR",
    "POS_CASH_balance": "SK_ID_CURR",
    "credit_card_balance": "SK_ID_CURR",
    "installments_payments": "SK_ID_CURR",
}

# Column types are guessed from file contents. A small batch can mislead the guess (no rows at all, or
# only digits in bureau_balance.STATUS), so each table gets one typed row for a placeholder applicant,
# which is removed from the result.
PLACEHOLDER = "-1"
TEXT_COLUMNS = ("STATUS", "CREDIT_ACTIVE", "CREDIT_TYPE", "NAME_CONTRACT_STATUS")


def add_placeholder_row(path: Path) -> None:
    columns = pd.read_csv(path, nrows=0).columns
    row = {c: PLACEHOLDER if c.startswith("SK_ID") else "X" if c in TEXT_COLUMNS else "0.5" for c in columns}
    pd.DataFrame([row]).to_csv(path, mode="a", header=False, index=False)


def filter_csv(source: Path, target: Path, column: str, keep: set[str], chunk: int = 1_000_000) -> set[str]:
    """Copy rows whose `column` is in `keep`, as text so no value is re-formatted.

    Returns the SK_ID_BUREAU values that were kept (used for bureau_balance).
    """
    bureau_ids: set[str] = set()
    first = True
    for part in pd.read_csv(source, dtype=str, keep_default_na=False, chunksize=chunk):
        part = part[part[column].isin(keep)]
        if "SK_ID_BUREAU" in part.columns:
            bureau_ids.update(part["SK_ID_BUREAU"])
        part.to_csv(target, mode="w" if first else "a", header=first, index=False)
        first = False
    if first:  # header-only file: some pandas versions yield no chunk at all
        pd.read_csv(source, nrows=0).to_csv(target, index=False)
    return bureau_ids


def prepare_batch(raw_dir: Path, application: Path | None = None, work_dir: Path | None = None, log=print) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    application = Path(application) if application else raw_dir / "application.csv"
    # A silently missing table would make everyone look like "no history", so stop instead.
    missing = [p.name for p in [application, *(raw_dir / f"{t}.csv" for t in HISTORY)] if not p.exists()]
    if missing:
        raise FileNotFoundError(f"batch is incomplete, missing: {', '.join(missing)}")

    applications = pd.read_csv(application).drop(columns=["TARGET"], errors="ignore")
    if applications.empty:
        raise ValueError("batch has no applications")
    if not applications.SK_ID_CURR.is_unique:
        raise ValueError("SK_ID_CURR must be unique: one row per application")
    if (applications.SK_ID_CURR < 0).any():
        raise ValueError("negative SK_ID_CURR is reserved")
    placeholder = applications.iloc[[0]].assign(SK_ID_CURR=int(PLACEHOLDER))
    batch = clean_application(pd.concat([applications, placeholder], ignore_index=True))

    with tempfile.TemporaryDirectory(dir=work_dir) as tmp:
        tmp_dir = Path(tmp)
        keep = {"SK_ID_CURR": set(applications.SK_ID_CURR.astype(str))}
        for table, column in HISTORY.items():
            log(f"filtering {table}")
            ids = filter_csv(raw_dir / f"{table}.csv", tmp_dir / f"{table}.csv", column, keep[column])
            add_placeholder_row(tmp_dir / f"{table}.csv")
            if table == "bureau":
                keep["SK_ID_BUREAU"] = ids | {PLACEHOLDER}

        # Both functions expect two frames; the second one is an empty placeholder.
        batch, _, _, _ = attach_history(batch, batch.iloc[:0], tmp_dir)
        con = A2.connect(threads=1)
        try:
            batch, _, _, _ = attach_all(batch, batch.iloc[:0], tmp_dir, con, log)
        finally:
            con.close()

    batch = batch[batch.sk_id_curr != int(PLACEHOLDER)].reset_index(drop=True)
    assert len(batch) == len(applications) and batch.sk_id_curr.is_unique, "row count or key changed"
    return batch


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prepare raw tables of new applications for scoring or monitoring.")
    ap.add_argument("--raw", type=Path, required=True, help="folder with the history tables")
    ap.add_argument("--application", type=Path, help="application CSV (default: <raw>/application.csv)")
    ap.add_argument("--out", type=Path, default=Path("data/interim/batch.parquet"))
    args = ap.parse_args(argv)
    batch = prepare_batch(args.raw, args.application)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    batch.to_parquet(args.out, index=False)
    print(f"{len(batch):,} applications, {batch.shape[1]} columns -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
