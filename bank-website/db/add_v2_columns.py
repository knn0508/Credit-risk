"""Demo bank DB-yə v2 aqreqat sütunlarını (w_, trend_, prevst_, bureauac_) əlavə edir — KOPYA üzərində.

Mənbə: data/credit.duckdb `application_test` (processed_v2, target-siz), read-only, sk_id_curr ilə lookup.
Orijinal DB-yə TOXUNULMUR: --src kopyalanır --out-a, dəyişiklik yalnız --out-dadır. Mövcud sətirlər (o cümlədən
istifadəçinin formdan əlavə etdiyi müraciətçilər) silinmir; application_test-də tapılmayan sətirlərdə v2 sütunları NULL
qalır (API tarixçəsiz müraciətçi qaydasını tətbiq edir: api/no_history.py).
Real bank.db-ni əvəz etmək Agent 01/insan qərarıdır:  cp bank.db bank.db.bak && cp <out> bank.db
Usage: python bank-website/db/add_v2_columns.py --out /tmp/bank_v2.db [--src bank-website/db/bank.db] [--force]
"""
import argparse
import shutil
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V2_PREFIXES = ("w_", "trend_", "prevst_", "bureauac_")
HISTORY_FLAGS = ("bureau_has_history", "previous_application_has_history", "pos_cash_balance_has_history",
                 "credit_card_balance_has_history", "installments_payments_has_history")


def sql_type(duck_type: str) -> str:
    t = duck_type.upper()
    if "INT" in t:
        return "INTEGER"
    if any(k in t for k in ("DOUBLE", "FLOAT", "REAL", "DECIMAL")):
        return "REAL"
    return "TEXT"


def migrate(src: Path, out: Path, db: Path = ROOT / "data" / "credit.duckdb", force: bool = False) -> dict:
    import duckdb
    src, out = Path(src).resolve(), Path(out).resolve()
    if src == out:
        raise SystemExit("--out --src ilə eyni ola bilməz (orijinal DB dəyişdirilmir)")
    if out.exists() and not force:
        raise SystemExit(f"{out} artıq var (--force)")
    shutil.copy2(src, out)
    con = sqlite3.connect(out)
    try:
        have = {r[1] for r in con.execute("PRAGMA table_info(customers)")}
        n_before = con.execute("SELECT count(*) FROM customers").fetchone()[0]
        # yalnız dataset-dən gələn sətirlər (history bayraqları dolu). Formdan əlavə olunan müraciətçinin sk_id_curr-u
        # max+1-dir və real application_test id-si ilə üst-üstə düşə bilər -> başqasının tarixçəsi yazılmamalıdır.
        flags = " AND ".join(f'"{h}" IS NOT NULL' for h in HISTORY_FLAGS)
        ids = [r[0] for r in con.execute(f"SELECT sk_id_curr FROM customers WHERE {flags}")]
        dk = duckdb.connect(str(db), read_only=True)
        try:
            types = {r[0]: r[1] for r in dk.execute("DESCRIBE application_test").fetchall()}
            v2 = [c for c in types if c.startswith(V2_PREFIXES) and c not in have]
            dk.register("ids", __import__("pandas").DataFrame({"sk_id_curr": ids}))
            df = dk.execute("SELECT t.sk_id_curr, " + ", ".join(f't."{c}"' for c in v2) +
                            " FROM application_test t JOIN ids USING (sk_id_curr)").fetchdf()
        finally:
            dk.close()
        assert df.sk_id_curr.is_unique, "application_test-də sk_id_curr təkrarlanır"
        for c in v2:
            con.execute(f'ALTER TABLE customers ADD COLUMN "{c}" {sql_type(types[c])}')
        if not v2:  # artıq miqrasiya olunub (idempotent)
            con.commit()
            n_after = con.execute("SELECT count(*) FROM customers").fetchone()[0]
            return {"rows": n_after, "v2_columns_added": 0, "matched": 0, "dataset_rows": len(ids),
                    "skipped_form_applicants": n_before - len(ids)}
        sets = ", ".join(f'"{c}" = ?' for c in v2)
        rows = [tuple(None if v != v else (v.item() if hasattr(v, "item") else v) for v in r[1:]) + (int(r[0]),)
                for r in df.itertuples(index=False)]
        con.executemany(f"UPDATE customers SET {sets} WHERE sk_id_curr = ?", rows)
        con.commit()
        n_after = con.execute("SELECT count(*) FROM customers").fetchone()[0]
    finally:
        con.close()
    assert n_after == n_before, "sətir sayı dəyişdi"
    return {"rows": n_after, "v2_columns_added": len(v2), "matched": len(df), "dataset_rows": len(ids),
            "skipped_form_applicants": n_before - len(ids)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(Path(__file__).resolve().parent / "bank.db"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--db", default=str(ROOT / "data" / "credit.duckdb"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    print(migrate(Path(a.src), Path(a.out), Path(a.db), a.force))
