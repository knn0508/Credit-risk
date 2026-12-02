# Dataset DB: `data/credit.duckdb` (Agent 02)
Single DuckDB file = processed_v2 + split labels. Built from `data/processed_v2` (data_version in `meta`). Never overwritten without `--force`.
Build: `python -m src.data.db build [--force]` (about 15 s, 243 MB). Inspect: `python -m src.data.db info`.

| object | content |
|---|---|
| `application_train` | processed_v2 train, 347 columns incl. `target`, 307,511 rows, original row order |
| `application_test` | processed_v2 test, 346 columns, **no target column**, 48,744 rows (diagnostics only) |
| `split` | `sk_id_curr`, `ord` (row position in application_train), `role` ('train' 246,008 / 'holdout' 61,503), `fold` 0-4 for train rows (NULL for holdout) |
| `meta` | key/value JSON: data_version, built_at_utc, row counts, seed 42, holdout_size, cv_folds, source files, dtypes |
| `v_train` | application_train rows with role='train' + `fold`, ordered by `ord` |
| `v_holdout` | rows with role='holdout', ordered by `ord` |

**Naming: holdout = the validation set of the protocol (decisions/0001/0005).** It is for the final report only, not tuning or thresholds.
Split labels are produced by calling `src.models.protocol.make_split` / `cv_folds` (seed from configs/training.yaml = 42) exactly as train_baseline/benchmark do; the build asserts they equal `artifacts/models/xgb-20261125-e5bb45f/split.json`.
Folds are positional on the train rows in original order, i.e. identical to `cv.run_cv(Xt, yt, ...)`. The test table cannot be joined to a target: `split` holds only train ids and test has no target column.

Loader (`src/data/db.py`): `load_table(name, columns=None, db_path=None)`, `load_split('train'|'holdout')`; dtypes and column order equal the parquet (checked with `assert_frame_equal(check_exact=True)`).
Swap for Agent 04: `pd.read_parquet("data/processed_v2/application_train.parquet")` -> `load_table("application_train")`.
SQL: `duckdb.connect("data/credit.duckdb", read_only=True).execute("select fold, count(*), avg(target) from v_train group by 1").fetchdf()`.
Note: `data/` is the shared junction, so the file lives in the main repo's data/ (git-ignored).
