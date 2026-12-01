"""Ablation konfiqləri (A8/A9): baseline + hər namizəd qrup + hamısı + hər removal qrupu.
Hər variant = training.yaml-un surəti + `feature_groups` və `drop_features` açarları + manifest-də hazır əmr.
Yalnız CPU, model öyrətmir. Runner (src/models, Agent 04) hook-u: docs/agent-handoffs/03-to-04-ablation-plan.md.

  python -m src.features.ablation_config --out artifacts/ablation          # konfiqləri + manifest.json yaz
  python -m src.features.ablation_config --dry-run                         # hər variantın feature sayı (modelsiz)
"""
import argparse
import json
from pathlib import Path

import yaml

from .candidate_features import ALL_GROUPS, FEATURE_GROUPS, add_feature_groups, group_columns
from .removal_groups import REMOVAL_GROUPS, removal_columns

BASE_CONFIG = "configs/training.yaml"


def variants(kinds=("baseline", "add", "removal")) -> list:
    v = []
    if "baseline" in kinds:
        v.append({"name": "baseline", "kind": "baseline", "feature_groups": [], "drop_groups": []})
    if "add" in kinds:
        v += [{"name": f"add_{g}", "kind": "add", "feature_groups": [g], "drop_groups": []} for g in ALL_GROUPS]
        v.append({"name": "add_all", "kind": "add", "feature_groups": list(ALL_GROUPS), "drop_groups": []})
    if "removal" in kinds:
        v += [{"name": n, "kind": "removal", "feature_groups": [], "drop_groups": [n]} for n in REMOVAL_GROUPS]
    return v


def command(v: dict, config_path: str, models: str = "xgb") -> str:
    """Hook-lu runner üçün (benchmark.py --feature-groups mövcuddursa). --drop artıq runner-də var."""
    c = f"python -m src.models.benchmark --config {config_path} --models {models} --tag -ab-{v['name']}"
    if v["feature_groups"]:
        c += " --feature-groups " + " ".join(v["feature_groups"])
    if v["drop_groups"]:
        c += " --drop " + " ".join(removal_columns(*v["drop_groups"]))
    return c


def emit(out_dir: str, base_config: str = BASE_CONFIG, kinds=("baseline", "add", "removal"), models: str = "xgb") -> list:
    base = yaml.safe_load(Path(base_config).read_text(encoding="utf-8"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for v in variants(kinds):
        cfg = {**base, "feature_groups": v["feature_groups"], "drop_features": removal_columns(*v["drop_groups"]),
               "ablation_name": v["name"]}
        path = out / f"{v['name']}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        manifest.append({**v, "config": str(path).replace("\\", "/"), "n_drop": len(cfg["drop_features"]),
                         "n_added": len(group_columns(v["feature_groups"])),
                         "command": command(v, str(path).replace("\\", "/"), models)})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def dry_run(base_config: str = BASE_CONFIG) -> list:
    """Hook-un nəticəsini lokal təkrarlayır: load_xy -> add_feature_groups -> drop. Model YOXDUR, GPU YOXDUR."""
    from src.models import protocol
    from src.models.train_baseline import load_xy
    cfg = protocol.load_config(base_config)
    X, _, _ = load_xy(cfg)
    rows = []
    for v in variants():
        Xv = add_feature_groups(X, v["feature_groups"])
        drop = removal_columns(*v["drop_groups"])
        miss = [c for c in drop if c not in Xv.columns]
        rows.append({"name": v["name"], "n_features": Xv.shape[1] - len(set(drop) & set(Xv.columns)), "n_drop": len(drop),
                     "missing_drop_cols": miss})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/ablation")
    ap.add_argument("--config", default=BASE_CONFIG)
    ap.add_argument("--models", default="xgb")
    ap.add_argument("--kinds", nargs="+", default=["baseline", "add", "removal"], choices=["baseline", "add", "removal"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        for r in dry_run(a.config):
            print(r)
        return
    for m in emit(a.out, a.config, tuple(a.kinds), a.models):
        print(m["name"], "|", m["command"][:160])


if __name__ == "__main__":
    main()
