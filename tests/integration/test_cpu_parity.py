"""deployment/check_cpu_parity.py: lokal (Docker-siz) yoxlama + istəyə bağlı Docker testi (CHECK_DOCKER_PARITY=1)."""
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.mock.make_ensemble import make_ensemble_bundle

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("check_cpu_parity", ROOT / "deployment" / "check_cpu_parity.py")
parity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parity)


def test_make_and_check_roundtrip_on_ensemble(tmp_path, capsys):
    d = make_ensemble_bundle(tmp_path / "e", "stack")
    ref = tmp_path / "ref.json"
    assert parity.main(["make-reference", "--bundle", str(d), "--out", str(ref), "--n", "50"]) == 0
    r = json.loads(ref.read_text())
    assert r["n"] == 50 and "ext_source_2" not in json.dumps(r)  # giriş sətirləri referansa yazılmır
    assert parity.main(["check", "--bundle", str(d), "--ref", str(ref)]) == 0


def test_check_detects_numeric_mismatch(tmp_path):
    d = make_ensemble_bundle(tmp_path / "e", "average")
    ref = tmp_path / "ref.json"
    parity.main(["make-reference", "--bundle", str(d), "--out", str(ref), "--n", "20"])
    r = json.loads(ref.read_text())
    r["p_raw"][0] += 1e-3
    ref.write_text(json.dumps(r))
    assert parity.main(["check", "--bundle", str(d), "--ref", str(ref)]) == 1


def test_load_failure_is_reported_as_blocker(tmp_path, capsys):
    d = make_ensemble_bundle(tmp_path / "e", "average")
    ref = tmp_path / "ref.json"
    parity.main(["make-reference", "--bundle", str(d), "--out", str(ref), "--n", "20"])
    (d / "components" / "lr" / "model.joblib").write_bytes(b"not a pickle")  # yükləmə xətası simulyasiyası
    assert parity.main(["check", "--bundle", str(d), "--ref", str(ref)]) == 2
    assert "BLOCKER" in capsys.readouterr().out


def test_version_report_flags_mismatch(tmp_path):
    req = tmp_path / "r.txt"
    req.write_text("numpy==0.0.1\n# comment\nnot-installed-pkg==1.0\n")
    issues = parity.version_report(req, {"library_versions": {"scikit-learn": "0.0.1"}}, {"python": "2.7.0"})
    joined = "\n".join(issues)
    assert "numpy==0.0.1" in joined and "not-installed-pkg" in joined
    assert "training scikit-learn==0.0.1" in joined and "training python 2.7.0" in joined


@pytest.mark.skipif(os.environ.get("CHECK_DOCKER_PARITY") != "1" or shutil.which("docker") is None,
                    reason="Docker parity: CHECK_DOCKER_PARITY=1 + işləyən docker lazımdır (BUNDLE_DIR, PARITY_REF env)")
def test_docker_image_loads_bundle_with_pinned_versions():
    bundle, ref = os.environ["BUNDLE_DIR"], os.environ["PARITY_REF"]
    subprocess.run(["docker", "build", "-f", "deployment/Dockerfile", "-t", "credit-api:parity", "."], cwd=ROOT, check=True)
    out = subprocess.run(
        ["docker", "run", "--rm", "-v", f"{bundle}:/models/current:ro", "-v", f"{ref}:/ref.json:ro",
         "-v", f"{ROOT / 'deployment'}:/srv/deployment:ro", "credit-api:parity", "python",
         "deployment/check_cpu_parity.py", "check", "--bundle", "/models/current", "--ref", "/ref.json"],
        capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr  # rc=2 → BLOCKER (bundle image-də yüklənmədi)
