"""Sintetik kiçik ensemble bundle (decisions/0006). Yalnız test; real model deyil. CPU."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression as LR

from tests.mock.make_bundle import FEATURES


def make_ensemble_bundle(path: Path, kind: str = "average", weights=(0.7, 0.3), shap_component=None,
                         subset_component: bool = False, drop_component_file: bool = False,
                         status: str = "unvalidated") -> Path:
    """xgboost (CPU) + logreg komponentləri, ortaq preprocessor.joblib; komponentlər xam estimatordur (Pipeline deyil)."""
    import xgboost as xgb
    for sub in ("xgb", "lr"):
        (path / "components" / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(600, len(FEATURES))), columns=FEATURES)
    y = (X.iloc[:, 1] - X.iloc[:, 0] + 0.5 * rng.normal(size=600) > 0).astype(int)
    pre = ColumnTransformer([("num", SimpleImputer(), FEATURES)]).fit(X)
    Xt = pre.transform(X)
    m_xgb = xgb.XGBClassifier(n_estimators=20, max_depth=3, device="cpu", random_state=0).fit(Xt, y)
    sub_names = [f"num__{FEATURES[0]}", f"num__{FEATURES[1]}"]
    Xl = Xt[:, :2] if subset_component else Xt
    m_lr = LR().fit(Xl, y)
    joblib.dump(pre, path / "preprocessor.joblib")
    joblib.dump(m_xgb, path / "components" / "xgb" / "model.joblib")
    joblib.dump(m_lr, path / "components" / "lr" / "model.joblib")
    (path / "components" / "lr" / "feature_names.json").write_text(json.dumps(sub_names))
    comps = [{"name": "xgb", "algorithm": "xgb", "path": "components/xgb/model.joblib", "weight": weights[0],
              "train_device": "cuda"},
             {"name": "lr", "algorithm": "logreg", "path": "components/lr/model.joblib", "weight": weights[1]}]
    if subset_component:
        comps[1]["feature_names_path"] = "components/lr/feature_names.json"
    ens = {"type": kind, "components": comps, "meta_model": None, "output": "p_raw"}
    if kind == "stack":
        P = np.column_stack([m_xgb.predict_proba(Xt)[:, 1], m_lr.predict_proba(Xl)[:, 1]])
        joblib.dump(LR().fit(P, y), path / "meta.joblib")
        ens["meta_model"] = "meta.joblib"
    if drop_component_file:
        (path / "components" / "lr" / "model.joblib").unlink()
    X.sample(200, random_state=0).to_parquet(path / "background.parquet")
    (path / "feature_names.json").write_text(json.dumps(FEATURES))
    (path / "risk_policy.json").write_text(json.dumps(
        {"version": "mock", "low_max": 0.3, "medium_max": 0.6, "business_approval": "approved"}))
    meta = {"model_version": f"ens{kind}-20260101-0000000", "algorithm": f"ensemble-{kind}",
            "created_at": "2026-01-01T00:00:00Z", "feature_count": len(FEATURES), "metrics": {"roc_auc": 0.5},
            "calibrated": False, "validation_status": status, "risk_policy_version": "mock",
            "excluded_protected_features": ["code_gender"], "ensemble": ens}
    if shap_component:
        meta["shap_component"] = shap_component
    (path / "metadata.json").write_text(json.dumps(meta))
    return path
