"""CPU-only parity yoxlaması: GPU-da öyrədilmiş bundle deployment mühitində (pinned versiyalar) eyni proqnozu verirmi?

İki rejim:
  make-reference  (TRENING mühitində, bir dəfə)  referans JSON yaradır: background.parquet-in ilk N sətri üçün p_raw və
                  p_final + training versiyaları. Giriş sətirləri JSON-a YAZILMIR (yalnız sətir indeksləri; real sətirlər bundle-dadır).
                  Referans GPU-dan olmalıdırsa `--keep-device` ilə işlədin (default: inference CPU-ya məcbur edilir).
  check           (DEPLOYMENT image-də)  bundle-ı API-nin öz yükləyicisi ilə yükləyir, eyni sətirləri skorlayır, referansla
                  müqayisə edir (|Δ| ≤ tol, default 1e-6) və deployment/requirements.txt pin-lərini quraşdırılmış
                  versiyalarla + bundle.metadata.library_versions + referansdakı training versiyaları ilə müqayisə edir.

Çıxış kodu: 0 OK; 1 rəqəmsal uyğunsuzluq; 2 BUNDLE YÜKLƏNMƏDİ (BLOCKER — versiya uyğunsuzluğu üçün workaround yoxdur,
                  yalnız hesabat); 3 pin uyğunsuzluğu (yalnız --strict-versions ilə).

Docker nümunəsi (repo kökündən; bundle və referans read-only qoşulur):
  docker build -f deployment/Dockerfile -t credit-api .
  docker run --rm -v "$PWD/artifacts/models/<ver>:/models/current:ro" -v "$PWD/ref.json:/ref.json:ro" \
     -v "$PWD/deployment:/srv/deployment:ro" credit-api python deployment/check_cpu_parity.py check \
     --bundle /models/current --ref /ref.json --requirements deployment/requirements.txt
Lokal (Docker-siz) eyni skript: python deployment/check_cpu_parity.py check --bundle ... --ref ...
"""
from __future__ import annotations

import argparse
import importlib.metadata as im
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (Path.cwd(), ROOT):  # lokalda repo kökü, image-də /srv
    if (p / "api").is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TRACKED = ("numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "catboost", "joblib", "scipy", "shap", "pyarrow")


def installed(dist: str) -> str | None:
    names = [dist] + {"xgboost-cpu": ["xgboost"], "xgboost": ["xgboost-cpu"]}.get(dist, [])  # xgboost-cpu vs xgboost dist adları
    for n in names:
        try:
            return im.version(n)
        except im.PackageNotFoundError:
            continue
    return None


def env_versions() -> dict:
    return {"python": platform.python_version(), **{d: installed(d) for d in TRACKED}}


def parse_pins(path: Path) -> dict[str, str]:
    pins = {}
    for line in path.read_text().splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            n, v = line.split("==", 1)
            pins[n.split("[")[0].strip().lower()] = v.strip()
    return pins


def version_report(req: Path | None, bundle_meta: dict, ref_env: dict | None) -> list[str]:
    """Uyğunsuzluqların siyahısı (boşdursa uyğundur)."""
    issues = []
    if req and req.exists():
        for n, v in parse_pins(req).items():
            got = installed(n)
            if got is None:
                issues.append(f"requirements pin {n}=={v}: quraşdırılmayıb")
            elif got != v:
                issues.append(f"requirements pin {n}=={v}, quraşdırılmış {got}")
    train = {**(bundle_meta.get("library_versions") or {}), **{k: v for k, v in (ref_env or {}).items() if v}}
    cur = env_versions()
    for lib, tv in train.items():
        if lib in cur and cur[lib] is not None and cur[lib] != tv:
            issues.append(f"training {lib}=={tv}, bu mühit {cur[lib]}")
    if ref_env and ref_env.get("python") and ref_env["python"].split(".")[:2] != cur["python"].split(".")[:2]:
        issues.append(f"training python {ref_env['python']}, bu mühit {cur['python']}")
    return issues


def score_rows(bundle_dir: Path, n: int, device: str = "cpu"):
    from api import service
    from api.bundle import load_bundle
    from api import ensemble as ens_mod
    if device != "cpu":  # yalnız make-reference (training mühiti): as_trained = pickle-dakı device; cuda = GPU-ya məcbur
        def _set(est):
            if hasattr(est, "named_steps"):
                for s in est.named_steps.values():
                    _set(s)
            elif device == "cuda" and hasattr(est, "get_xgb_params"):
                est.set_params(device="cuda")
            return est
        ens_mod.force_cpu = _set
        import api.bundle as ab
        ab.force_cpu = _set
    b = load_bundle(bundle_dir, allow_dev=True)
    bg = pd.read_parquet(bundle_dir / "background.parquet").head(n)
    rows = [{k: (None if pd.isna(v) else v) for k, v in r.items()} for r in bg.to_dict("records")]
    X, _ = service.to_frame(b, rows)
    p_raw = np.asarray(b.model.predict_proba(X))[:, 1]
    p_final = np.array([p.prediction_probability for p in service.score(b, rows)])
    return b, p_raw, p_final


def xgb_devices(model) -> list[str]:
    out = []
    for est in ([c.model for c in model.components] if hasattr(model, "components") else [model]):
        steps = est.named_steps.values() if hasattr(est, "named_steps") else [est]
        out += [s.get_xgb_params().get("device") or "cpu" for s in steps if hasattr(s, "get_xgb_params")]
    return out


def cmd_make(a) -> int:
    d = Path(a.bundle)
    dev = "as_trained" if a.keep_device and a.device == "cpu" else a.device
    b, p_raw, p_final = score_rows(d, a.n, dev)
    ref = {"model_version": b.metadata["model_version"], "n": len(p_raw), "background_head": len(p_raw),
           "device_used_for_reference": dev, "xgb_devices": xgb_devices(b.model),
           "env": env_versions(), "p_raw": p_raw.tolist(), "p_final": p_final.tolist()}
    Path(a.out).write_text(json.dumps(ref))
    print(f"referans yazıldı: {a.out} (n={len(p_raw)}, device={dev}, xgb={ref['xgb_devices']})")
    return 0


def cmd_check(a) -> int:
    d = Path(a.bundle)
    ref = json.loads(Path(a.ref).read_text())
    meta = json.loads((d / "metadata.json").read_text())
    print("env:", json.dumps(env_versions()))
    try:
        b, p_raw, p_final = score_rows(d, ref["n"], "cpu")
    except Exception as e:  # noqa: BLE001 — versiya uyğunsuzluğu da daxil olmaqla HƏR yükləmə xətası BLOCKER-dir
        print(f"BLOCKER: bundle bu mühitdə yüklənmədi/skorlanmadı: {type(e).__name__}: {e}")
        for i in version_report(Path(a.requirements) if a.requirements else None, meta, ref.get("env")):
            print("  versiya:", i)
        return 2
    if b.metadata["model_version"] != ref["model_version"]:
        print(f"XƏTA: referans {ref['model_version']} üçündür, bundle {b.metadata['model_version']}")
        return 1
    worst = {"p_raw": float(np.max(np.abs(p_raw - np.array(ref["p_raw"])))),
             "p_final": float(np.max(np.abs(p_final - np.array(ref["p_final"]))))}
    issues = version_report(Path(a.requirements) if a.requirements else None, meta, ref.get("env"))
    print(f"max|Δ| p_raw={worst['p_raw']:.3e} p_final={worst['p_final']:.3e} (tol {a.tol:g}, n={ref['n']})")
    for i in issues:
        print("  VERSION MISMATCH:", i)
    if max(worst.values()) > a.tol:
        print("FAIL: CPU proqnozu referansdan fərqlənir")
        return 1
    if issues and a.strict_versions:
        return 3
    print("OK" + (" (versiya uyğunsuzluqları yuxarıda)" if issues else ""))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make-reference")
    m.add_argument("--bundle", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--n", type=int, default=200)
    m.add_argument("--keep-device", action="store_true", help="= --device as_trained (pickle-dakı device)")
    m.add_argument("--device", choices=["cpu", "as_trained", "cuda"], default="cpu",
                   help="cuda: xgboost-u GPU-da proqnozlaşdır (pickle device=cpu olsa da); gpu.lock altında işlət")
    c = sp.add_parser("check")
    c.add_argument("--bundle", required=True)
    c.add_argument("--ref", required=True)
    c.add_argument("--tol", type=float, default=1e-6)
    c.add_argument("--requirements", default=str(ROOT / "deployment" / "requirements.txt"))
    c.add_argument("--strict-versions", action="store_true")
    a = ap.parse_args(argv)
    return cmd_make(a) if a.cmd == "make-reference" else cmd_check(a)


if __name__ == "__main__":
    sys.exit(main())
