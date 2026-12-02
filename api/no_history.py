"""Tarixçəsi olmayan (yeni forma) müraciətçi üçün aqreqat sütunların dəyərləri — train semantikasından, əl ilə siyahı yoxdur.

Qayda train-dən (data/credit.duckdb v_train) ölçülür: 5 mənbənin hamısında `*_has_history = 0` olan sətirlərdə
  * sütun həmişə 0-dırsa  -> 0   (count / has_history / sum-of-flags: "tarixçə yoxdur" = 0, NaN deyil)
  * sütun həmişə NULL-dırsa -> null (ratio / mean / days_since: model NaN görür, train-də olduğu kimi)
  * başqa hal -> "inconsistent" (istifadə olunmur, hesabatda göstərilir).
Namizəd sütunlar: sample-schema.json-da group=="aggregate" + v2 prefiksləri (w_, trend_, prevst_, bureauac_).
Nəticə api/no_history_defaults.json-a yazılır (yalnız sütun adları + 0/null; real sətir yoxdur).
Yenidən generasiya: python -m api.no_history
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "no_history_defaults.json"
V2_PREFIXES = ("w_", "trend_", "prevst_", "bureauac_")
HISTORY_FLAGS = ("bureau_has_history", "previous_application_has_history", "pos_cash_balance_has_history",
                 "credit_card_balance_has_history", "installments_payments_has_history")


def build(db_path=ROOT / "data" / "credit.duckdb", schema_path=ROOT / "docs" / "data" / "sample-schema.json") -> dict:
    import duckdb
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        cols = [r[0] for r in con.execute("DESCRIBE v_train").fetchall()]
        agg = {f["name"] for f in json.loads(Path(schema_path).read_text(encoding="utf-8"))["fields"]
               if f["group"] == "aggregate"}
        cand = [c for c in cols if c in agg or c.startswith(V2_PREFIXES)]
        where = " AND ".join(f'"{h}" = 0' for h in HISTORY_FLAGS)
        n = con.execute(f"SELECT count(*) FROM v_train WHERE {where}").fetchone()[0]
        exprs = ", ".join(f'count("{c}"), sum(CASE WHEN "{c}" = 0 THEN 1 ELSE 0 END)' for c in cand)
        r = con.execute(f"SELECT {exprs} FROM v_train WHERE {where}").fetchone()
        meta = dict(con.execute("SELECT key, value FROM meta").fetchall()) if "meta" in {
            t[0] for t in con.execute("SHOW TABLES").fetchall()} else {}
    finally:
        con.close()
    zero, null, bad = [], [], []
    for i, c in enumerate(cand):
        nonnull, zeros = r[2 * i], r[2 * i + 1] or 0
        (zero if nonnull == n and zeros == n else null if nonnull == 0 else bad).append(c)
    return {"source": "data/credit.duckdb v_train, rows with all *_has_history = 0", "n_rows": n,
            "data_version": str(meta.get("data_version", "")).strip('"'),
            "zero": sorted(zero), "null": sorted(null), "inconsistent": sorted(bad)}


_cache: dict | None = None


def defaults(feature_names: list[str]) -> dict:
    """Bundle feature-larından tarixçəsiz müraciətçi üçün {sütun: 0} (null-lar göndərilmir → NaN)."""
    global _cache
    if _cache is None:
        _cache = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"zero": []}
    z = set(_cache["zero"])
    return {c: 0 for c in feature_names if c in z}


if __name__ == "__main__":
    d = build()
    OUT.write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")
    print(f"n_rows={d['n_rows']} zero={len(d['zero'])} null={len(d['null'])} inconsistent={d['inconsistent']}")
