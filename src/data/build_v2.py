"""Build data/processed_v2/{application_train,application_test}.parquet = existing processed columns (unchanged) + v2 aggregates.

Does NOT touch data/processed/ (shared). Output: processed_v2/{application_*.parquet, new_columns.json, schema.json, build_report.json}.
Usage: python -m src.data.build_v2 [--threads 1] [--memory-limit 3GB] [--out data/processed_v2]
Deterministic (no randomness). TARGET is carried through from the base file only; no aggregate reads it.
"""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import aggregate_v2 as A2
from src.data.build import KEY as _K, data_version, safe_left_join, _git_commit
from src.data.drift import drift_table

KEY = _K.lower()
GROUP_ORDER = ("w", "trend", "prevst", "bureauac")
V2_CONTRACT = "data-contract v1.0 + v2 additive columns (proposal, not yet in contract)"


def code_hash():
    return hashlib.sha256(Path(A2.__file__).read_bytes()).hexdigest()


def attach_all(train, test, raw_dir, con, log=print):
    """Attach every v2 aggregate with row-count / key-uniqueness checks. Returns (train, test, registry, stats)."""
    app_ids = set(train[KEY]) | set(test[KEY])
    n_tr, n_te = len(train), len(test)
    reg_all, stats = [], {}
    for table, (fname, fn) in A2.AGGREGATORS.items():
        t0 = time.time()
        agg, reg = fn(con, str(Path(raw_dir) / fname))
        agg.index.name = KEY
        outside = int((~agg.index.isin(list(app_ids))).sum())
        agg = agg[agg.index.isin(list(app_ids))]
        assert agg.index.is_unique
        train, test = safe_left_join(train, agg), safe_left_join(test, agg)
        assert len(train) == n_tr and len(test) == n_te
        assert train[KEY].is_unique and test[KEY].is_unique
        for r in reg:  # true counts: customers with no rows -> 0
            if r["fill0"]:
                for d in (train, test):
                    d[r["column"]] = d[r["column"]].fillna(0).astype("int32")
        stats[table] = {"customers_in_agg": int(len(agg)), "agg_ids_outside_application": outside,
                        "new_columns": len(reg), "seconds": round(time.time() - t0, 1)}
        log(f"{table}: {len(agg):,} customers, {len(reg)} cols, {stats[table]['seconds']}s")
        reg_all += reg
    return train, test, reg_all, stats


def column_stats(train, test, registry):
    cols = [r["column"] for r in registry]
    dr = drift_table(train[cols], test[cols]).set_index("column")
    rows = []
    for r in registry:
        c = r["column"]
        rows.append({**{k: r[k] for k in ("column", "group", "source_table", "desc")},
                     "dtype": str(train[c].dtype),
                     "null_pct_train": round(float(train[c].isna().mean() * 100), 3),
                     "null_pct_test": round(float(test[c].isna().mean() * 100), 3),
                     "psi": float(dr.loc[c, "psi"]),
                     "smd": None if pd.isna(dr.loc[c, "smd"]) else float(dr.loc[c, "smd"])})
    return rows


def build_v2(raw_dir="data/raw", base_dir="data/processed", out_dir="data/processed_v2", threads=1,
             memory_limit="3GB", temp_dir=None, log=print):
    t_start = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train = pd.read_parquet(Path(base_dir) / "application_train.parquet")
    test = pd.read_parquet(Path(base_dir) / "application_test.parquet")
    base_cols = list(train.columns)
    base_train, base_test = train.copy(), test.copy()
    n_tr, n_te = len(train), len(test)
    base_schema = json.loads((Path(base_dir) / "schema.json").read_text(encoding="utf-8"))
    con = A2.connect(threads, memory_limit, temp_dir)
    train, test, registry, stats = attach_all(train, test, raw_dir, con, log)

    names = [r["column"] for r in registry]
    assert len(names) == len(set(names)), "duplicate new column names"
    assert not set(names) & set(base_cols), f"name collision with base: {set(names) & set(base_cols)}"
    assert all(n.split("_")[0] in GROUP_ORDER for n in names)
    # acceptance gates
    assert len(train) == n_tr and len(test) == n_te and train[KEY].is_unique and test[KEY].is_unique
    assert list(train.columns[:len(base_cols)]) == base_cols, "base column order changed"
    pd.testing.assert_frame_equal(train[base_cols], base_train, check_exact=True)
    pd.testing.assert_frame_equal(test[list(base_test.columns)], base_test, check_exact=True)
    assert "target" in train.columns and "target" not in test.columns
    assert train.target.sum() == base_train.target.sum()
    inf = {c: int(np.isinf(train[c]).sum() + np.isinf(test[c]).sum()) for c in names}
    assert sum(inf.values()) == 0, {c: v for c, v in inf.items() if v}

    train.to_parquet(out / "application_train.parquet", index=False)
    test.to_parquet(out / "application_test.parquet", index=False)
    cstats = column_stats(train, test, registry)
    groups = {g: [r["column"] for r in registry if r["group"] == g] for g in GROUP_ORDER}
    (out / "new_columns.json").write_text(json.dumps(groups, indent=1), encoding="utf-8")

    raw_ver = data_version(raw_dir)
    ver = hashlib.sha256((raw_ver["data_sha256"] + code_hash() + base_schema["meta"]["data_sha256"]).encode()).hexdigest()
    meta = {
        "contract_version": V2_CONTRACT, "data_version": "v2-" + ver[:13], "data_sha256": ver,
        "base_data_version": base_schema["meta"]["data_version"], "raw_data_version": raw_ver["data_version"],
        "aggregate_v2_code_sha256": code_hash(),
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": _git_commit(),
        "seed": None, "rows": {"train": n_tr, "test": n_te}, "n_columns": train.shape[1],
        "n_base_columns": len(base_cols), "n_new_columns": len(names), "threads": threads,
        "per_table": stats, "runtime_seconds": round(time.time() - t_start, 1),
        "bureau_balance_used": False, "target_used_in_aggregates": False,
    }
    base_by = {c["column"]: c for c in base_schema["columns"]}
    cols = []
    for c in train.columns:
        if c in base_by:
            cols.append({**base_by[c], "v2_new": False})
        else:
            s = next(x for x in cstats if x["column"] == c)
            cols.append({"column": c, "dtype": s["dtype"], "nullable": bool(s["null_pct_train"] or s["null_pct_test"]),
                         "null_pct_train": s["null_pct_train"], "null_pct_test": s["null_pct_test"],
                         "source_table": s["source_table"], "source_column": None, "stat": s["group"],
                         "role": "feature", "v2_new": True, "v2_group": s["group"], "psi": s["psi"], "description": s["desc"]})
    (out / "schema.json").write_text(json.dumps({"meta": meta, "columns": cols}, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "new_column_stats.json").write_text(json.dumps(cstats, indent=1, ensure_ascii=False), encoding="utf-8")
    return train, test, registry, cstats, meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--base", default="data/processed")
    ap.add_argument("--out", default="data/processed_v2")
    ap.add_argument("--threads", type=int, default=1, help="1 = bit-exact reproducible float sums (parallel float SUM order varies in last bits)")
    ap.add_argument("--memory-limit", default="3GB")
    ap.add_argument("--temp-dir", default="data/interim/duckdb_tmp")
    a = ap.parse_args(argv)
    Path(a.temp_dir).mkdir(parents=True, exist_ok=True)
    train, test, reg, cstats, meta = build_v2(a.raw, a.base, a.out, a.threads, a.memory_limit, a.temp_dir)
    print(f"train {train.shape} test {test.shape} data_version {meta['data_version']} runtime {meta['runtime_seconds']}s")


if __name__ == "__main__":
    main()
