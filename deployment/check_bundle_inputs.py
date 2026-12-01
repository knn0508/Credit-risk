"""Bundle feature_names.json ↔ giriş sxemi (docs/data/sample-schema.json) uyğunluğu. Əl ilə siyahı yoxdur.

Hər bundle feature-ı üçün mənbə: xam sxem sahəsi | src/features-dən törəmə (ft_*) | ÇATIŞMIR (inference-də həmişə null).
Yeni xam aqreqat sütunu bundle-a girəndə, amma sxemdə (src.data.sample, Agent 02) yoxdursa burada görünür →
Agent 02-dən sxemin/sample-ın yenidən generasiyasını (python -m src.data.sample) istə.
Usage: python deployment/check_bundle_inputs.py artifacts/models/<ver> [docs/data/sample-schema.json]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def coverage(bundle_dir: Path, schema_path: Path) -> dict:
    from api.service import _derived_names
    names = json.loads((bundle_dir / "feature_names.json").read_text())
    fields = {f["name"] for f in json.loads(schema_path.read_text(encoding="utf-8"))["fields"]}
    derived = set(_derived_names())
    out = {"raw": [n for n in names if n in fields], "derived": [n for n in names if n in derived and n not in fields],
           "missing": [n for n in names if n not in fields and n not in derived]}
    out["unused_schema_fields"] = sorted(fields - set(names))
    return out


if __name__ == "__main__":
    b = Path(sys.argv[1])
    s = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs" / "data" / "sample-schema.json"
    c = coverage(b, s)
    print({k: len(v) for k, v in c.items()})
    if c["missing"]:
        print("ÇATIŞMIR (sxemdə və src/features-də yoxdur):", c["missing"])
        sys.exit(1)
