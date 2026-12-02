"""DuckDB dataset store: data/credit.duckdb = processed_v2 + split labels (decisions/0001 protocol, seed 42).

Tables: application_train (with target), application_test (NO target column), split (sk_id_curr, ord = row position in application_train, role, fold), meta (key/value json).
Views: v_train (role='train', has fold), v_holdout (role='holdout' = the VALIDATION set of the protocol; fold NULL).
Usage: python -m src.data.db build [--force] [--src data/processed_v2] [--db data/credit.duckdb]
       python -m src.data.db info
Loader: load_table(name, columns=None), load_split('train'|'holdout') -> DataFrame with the same dtypes as the parquet.
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.models import protocol  # read-only import: the split must be identical to the current protocol

DEFAULT_DB = "data/credit.duckdb"
DEFAULT_SRC = "data/processed_v2"
TABLES = ("application_train", "application_test", "split", "meta")


def _cfg(cfg_path="configs/training.yaml"):
    c = protocol.load_config(cfg_path)
    return c["random_seed"], c["holdout_size"], c["cv_folds"]


def make_split_labels(train_df, seed, holdout_size, n_folds):
    """DataFrame(sk_id_curr, ord = row position in application_train, role, fold). Same calls as benchmark/train_baseline: make_split on all train rows, then
    cv_folds on the remaining train rows in original order (positional folds)."""
    ids, y = train_df["sk_id_curr"], train_df["target"]
    sp = protocol.make_split(ids, y, seed, holdout_size)
    tr = ids.isin(set(sp["train_ids"])).to_numpy()
    out = pd.DataFrame({"sk_id_curr": ids.to_numpy(), "ord": np.arange(len(ids)), "role": np.where(tr, "train", "holdout"), "fold": pd.array([None] * len(ids), dtype="Int64")})
    pos = np.flatnonzero(tr)
    for k, _, b in protocol.cv_folds(y[tr].reset_index(drop=True), seed, n_folds):
        out.loc[pos[b], "fold"] = k
    return out, sp


def build(src=DEFAULT_SRC, db_path=DEFAULT_DB, force=False, cfg_path="configs/training.yaml", check_split="artifacts/models/xgb-20261125-e5bb45f/split.json", log=print):
    db_path = Path(db_path)
    if db_path.exists() and not force:
        raise FileExistsError(f"{db_path} exists; refusing to overwrite (use --force)")
    t0 = time.time()
    src = Path(src)
    tr, te = pd.read_parquet(src / "application_train.parquet"), pd.read_parquet(src / "application_test.parquet")
    assert "target" in tr.columns and "target" not in te.columns
    seed, hs, nf = _cfg(cfg_path)
    split, sp = make_split_labels(tr, seed, hs, nf)
    if check_split and Path(check_split).exists():
        ref = json.loads(Path(check_split).read_text(encoding="utf-8"))
        assert ref["train_ids"] == sp["train_ids"] and ref["holdout_ids"] == sp["holdout_ids"], "split differs from the reference split.json"
        split_checked = check_split
    else:
        split_checked = None
    schema = json.loads((src / "schema.json").read_text(encoding="utf-8"))["meta"]
    meta = {"data_version": schema["data_version"], "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rows_train": len(tr), "rows_test": len(te), "n_train_role": int((split.role == "train").sum()),
            "n_holdout_role": int((split.role == "holdout").sum()), "seed": seed, "holdout_size": hs, "cv_folds": nf,
            "source_dir": str(src), "source_files": ["application_train.parquet", "application_test.parquet", "schema.json"],
            "split_reference_checked": split_checked, "validation_set": "role='holdout' (v_holdout)",
            "dtypes_train": {c: str(t) for c, t in tr.dtypes.items()}, "dtypes_test": {c: str(t) for c, t in te.dtypes.items()}}
    tmp = db_path.with_suffix(".duckdb.tmp")
    tmp.unlink(missing_ok=True)
    con = duckdb.connect(str(tmp))
    for name, df in (("application_train", tr), ("application_test", te), ("split", split)):
        con.register("_df", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM _df")
        con.unregister("_df")
    con.execute("CREATE TABLE meta (key VARCHAR PRIMARY KEY, value VARCHAR)")
    con.executemany("INSERT INTO meta VALUES (?, ?)", [(k, json.dumps(v)) for k, v in meta.items()])
    con.execute("CREATE VIEW v_train AS SELECT a.*, s.fold FROM application_train a JOIN split s USING (sk_id_curr) WHERE s.role = 'train' ORDER BY s.ord")
    con.execute("CREATE VIEW v_holdout AS SELECT a.* FROM application_train a JOIN split s USING (sk_id_curr) WHERE s.role = 'holdout' ORDER BY s.ord")
    con.close()
    if force and db_path.exists():
        db_path.unlink()
    os.replace(tmp, db_path)
    log(f"built {db_path} ({db_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s; data_version {meta['data_version']}")
    return meta


def _meta(con):
    return {k: json.loads(v) for k, v in con.execute("SELECT key, value FROM meta").fetchall()}


def _cast(df, dtypes):
    for c in df.columns:
        if c in dtypes and str(df[c].dtype) != dtypes[c]:
            df[c] = df[c].astype(dtypes[c])
    return df


def load_table(name, columns=None, db_path=None):
    """Read a table/view; dtypes restored to those of the source parquet. Column subset via `columns`."""
    con = duckdb.connect(str(db_path or DEFAULT_DB), read_only=True)
    try:
        cols = ", ".join(f'"{c}"' for c in columns) if columns else "*"
        df = con.execute(f"SELECT {cols} FROM {name}").fetchdf()
        m = _meta(con)
    finally:
        con.close()
    dt = m["dtypes_test"] if name == "application_test" else m["dtypes_train"]
    if name == "split":
        dt = {"fold": "Int64"}
    return _cast(df, dt)


def load_split(role, db_path=None, with_fold=True):
    """role 'train' (rows with fold 0-4, original order) or 'holdout' (validation set). Original column order and dtypes."""
    assert role in ("train", "holdout")
    df = load_table("v_train" if role == "train" else "v_holdout", db_path=db_path)
    if role == "train" and not with_fold:
        df = df.drop(columns="fold")
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "info"])
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.src, a.db, a.force)
    else:
        con = duckdb.connect(a.db, read_only=True)
        m = _meta(con)
        print({k: v for k, v in m.items() if not k.startswith("dtypes")})
        print(con.execute("SELECT role, fold, COUNT(*) n FROM split GROUP BY 1, 2 ORDER BY 1, 2").fetchdf())


if __name__ == "__main__":
    main()
