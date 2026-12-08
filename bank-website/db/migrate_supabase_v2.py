"""Supabase `customers`-ə v2 aqreqat sütunlarını YERİNDƏ əlavə edir (seed_supabase.py kimi DROP etmir).

1) cədvəlin lokal backup-u: data/backups/supabase_customers_<ts>.parquet (git-ignored);
2) bir tranzaksiyada: v2 sütunlarını ADD COLUMN, dataset müştərilərinin (history bayraqları dolu) dəyərlərini
   data/credit.duckdb application_test-dən sk_id_curr ilə UPDATE; formdan gələn müraciətçilərin dataset id-ləri ilə
   toqquşan sk_id_curr-unu DATASET_MAX_ID-dən yuxarıya köçürür (api/bank.py qaydası).
Təkrar işlədilə bilər (mövcud sütunlar əlavə olunmur). İşlət: DATABASE_URL=... python bank-website/db/migrate_supabase_v2.py [--dry-run]
"""
import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd
import psycopg

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from api.bank import DATASET_MAX_ID  # noqa: E402

V2_PREFIXES = ("w_", "trend_", "prevst_", "bureauac_")
FLAGS = ("bureau_has_history", "previous_application_has_history", "pos_cash_balance_has_history",
         "credit_card_balance_has_history", "installments_payments_has_history")


def pg_type(t: str) -> str:
    t = t.upper()
    return "BIGINT" if "INT" in t else "DOUBLE PRECISION" if any(k in t for k in ("DOUBLE", "FLOAT", "REAL", "DECIMAL")) else "TEXT"


def main(dry: bool) -> None:
    with psycopg.connect(os.environ["DATABASE_URL"], prepare_threshold=None) as con:
        cur = con.execute("SELECT * FROM customers")
        backup = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
        (ROOT / "data" / "backups").mkdir(parents=True, exist_ok=True)
        bpath = ROOT / "data" / "backups" / f"supabase_customers_{datetime.now():%Y%m%d_%H%M%S}.parquet"
        backup.to_parquet(bpath)
        have = set(backup.columns)
        dataset = backup.dropna(subset=list(FLAGS), how="all")
        form = backup.drop(dataset.index)
        dk = duckdb.connect(str(ROOT / "data" / "credit.duckdb"), read_only=True)
        types = {r[0]: r[1] for r in dk.execute("DESCRIBE application_test").fetchall()}
        v2 = [c for c in types if c.startswith(V2_PREFIXES) and c not in have]
        dk.register("ids", pd.DataFrame({"sk_id_curr": dataset.sk_id_curr.astype("int64")}))
        df = dk.execute("SELECT t.sk_id_curr" + "".join(f', t."{c}"' for c in v2) +
                        " FROM application_test t JOIN ids USING (sk_id_curr)").fetchdf() if v2 else pd.DataFrame()
        dk.close()
        clash = form[form.sk_id_curr <= DATASET_MAX_ID]
        print(f"backup {bpath.name}: {len(backup)} rows; dataset {len(dataset)}, form {len(form)} "
              f"(id clash {len(clash)}); v2 cols to add {len(v2)}, matched {len(df)}")
        if dry:
            return
        with con.transaction():
            for c in v2:
                con.execute(f'ALTER TABLE customers ADD COLUMN "{c}" {pg_type(types[c])}')
            if v2:
                sets = ", ".join(f'"{c}" = %s' for c in v2)
                rows = [tuple(None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in r[1:]) + (int(r[0]),)
                        for r in df.itertuples(index=False)]
                with con.cursor() as c2:
                    c2.executemany(f"UPDATE customers SET {sets} WHERE sk_id_curr = %s", rows)
            nxt = max(int(backup.sk_id_curr.max()), DATASET_MAX_ID) + 1
            for pin in clash.sort_values("sk_id_curr").pin:
                con.execute("UPDATE customers SET sk_id_curr = %s WHERE pin = %s", (nxt, pin))
                nxt += 1
            n = con.execute("SELECT count(*) FROM customers").fetchone()[0]
            assert n == len(backup), "sətir sayı dəyişdi"
            if v2:
                filled = con.execute(f'SELECT count(*) FROM customers WHERE "{v2[0]}" IS NOT NULL OR "{v2[1]}" IS NOT NULL').fetchone()[0]
                print(f"rows {n}; dataset rows with v2 values: {filled}")
        print("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args().dry_run)
