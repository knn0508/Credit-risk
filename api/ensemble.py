"""Ensemble bundle (decisions/0006): komponentlər → p_raw (average | weighted | stack). Sonra mövcud kalibrator/band axını.

EnsembleModel eyni predict_proba(X)->(n,2) interfeysini verir, ona görə api.service.score dəyişmir.
Komponent giriş qaydası (0006 şərhi):
  * komponent sklearn Pipeline-dırsa: xam feature_names DataFrame-i birbaşa verilir (feature_names_path varsa alt çoxluq);
  * əks halda bundle-ın preprocessor.joblib çıxışı verilir (feature_names_path varsa preprocessor ÇIXIŞ adlarından alt çoxluq);
    preprocessor yoxdursa xam sütunlar (alt çoxluq: xam adlar).
Inference yalnız CPU: xgboost komponentlərdə device="cpu" təyin olunur.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np

TYPES = ("average", "weighted", "stack")
TREE_ALGOS = ("xgb", "lgbm", "lightgbm", "catboost", "rf", "extratrees", "gbm")


class EnsembleError(Exception):
    """Ensemble kontraktı pozulub / fayl yoxdur (api.bundle bunu BundleError-a çevirir)."""


def force_cpu(est: Any) -> Any:
    """Inference CPU-only: xgboost-un device parametrini cpu-ya çəkir (Pipeline daxilində də)."""
    if hasattr(est, "named_steps"):
        for s in est.named_steps.values():
            force_cpu(s)
    elif hasattr(est, "set_params") and hasattr(est, "get_xgb_params"):
        est.set_params(device="cpu")
    return est


@dataclass
class Component:
    name: str
    algorithm: str
    model: Any
    weight: Optional[float] = None
    feature_names: Optional[list[str]] = None

    @property
    def is_pipeline(self) -> bool:
        return hasattr(self.model, "named_steps")


@dataclass
class EnsembleModel:
    type: str
    components: list[Component]
    preprocessor: Any = None
    meta_model: Any = None
    shap_component: Optional[str] = None
    _out_names: Any = field(default=None, repr=False)

    # --- skorlama ---
    def _inputs(self, comp: Component, X, cache: dict):
        if comp.is_pipeline or self.preprocessor is None:
            return X[comp.feature_names] if comp.feature_names else X
        if "Xt" not in cache:
            Xt = self.preprocessor.transform(X)
            cache["Xt"] = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
        Xt = cache["Xt"]
        if not comp.feature_names:
            return Xt
        if self._out_names is None:
            self._out_names = list(self.preprocessor.get_feature_names_out())
        return Xt[:, [self._out_names.index(n) for n in comp.feature_names]]

    def component_probas(self, X) -> np.ndarray:
        cache: dict = {}
        cols = [np.asarray(c.model.predict_proba(self._inputs(c, X, cache)))[:, 1] for c in self.components]
        return np.column_stack(cols)

    def predict_proba(self, X) -> np.ndarray:
        P = self.component_probas(X)
        if self.type == "average":
            p = P.mean(axis=1)
        elif self.type == "weighted":
            p = P @ np.array([c.weight for c in self.components])
        else:
            p = np.asarray(self.meta_model.predict_proba(P))[:, 1]
        return np.column_stack([1 - p, p])

    # --- info / SHAP ---
    def effective_weights(self) -> list[Optional[float]]:
        n = len(self.components)
        if self.type == "average":
            return [1.0 / n] * n
        if self.type == "weighted":
            return [float(c.weight) for c in self.components]
        coef = getattr(self.meta_model, "coef_", None)  # stack: meta LogReg əmsalı (log-odds, çəki deyil)
        return [float(v) for v in np.ravel(coef)] if coef is not None and np.size(coef) == n else [None] * n

    def info(self) -> dict:
        w = self.effective_weights()
        return {"type": self.type, "shap_component": self.shap_component,
                "components": [{"name": c.name, "algorithm": c.algorithm, "weight": wi}
                               for c, wi in zip(self.components, w)]}

    def shap_pipeline(self):
        """ShapExplainer üçün Pipeline(pre, clf); uyğun deyilsə EnsembleError."""
        from sklearn.pipeline import Pipeline
        comp = next(c for c in self.components if c.name == self.shap_component)
        if comp.is_pipeline:
            return comp.model
        if self.preprocessor is None or comp.feature_names:
            raise EnsembleError("shap_component üçün preprocessor yoxdur və ya komponent alt çoxluq istifadə edir")
        return Pipeline([("pre", self.preprocessor), ("clf", comp.model)])


def _default_shap_component(typ: str, comps: list[Component], meta_model) -> Optional[str]:
    trees = [c for c in comps if c.algorithm.split("-")[0].lower() in TREE_ALGOS]
    if not trees:
        return None
    if typ == "weighted":
        key = lambda c: c.weight
    elif typ == "stack" and np.size(getattr(meta_model, "coef_", [])) == len(comps):
        coef = dict(zip((c.name for c in comps), np.abs(np.ravel(meta_model.coef_))))
        key = lambda c: coef[c.name]
    else:
        key = lambda c: 0.0  # average: bərabər çəki → siyahıda birinci
    return max(trees, key=key).name  # max bərabərlikdə ilk elementi qaytarır


def _inside(root: Path, rel: str) -> Path:
    p = (root / rel).resolve()
    if root.resolve() not in p.parents:
        raise EnsembleError(f"yol bundle-dan kənardadır: {rel}")
    if not p.is_file():
        raise EnsembleError(f"fayl yoxdur: {rel}")
    return p


def load_ensemble(root: Path, meta: dict) -> EnsembleModel:
    spec = meta["ensemble"]
    typ = spec.get("type")
    if typ not in TYPES:
        raise EnsembleError(f"naməlum ensemble.type: {typ!r}")
    if spec.get("output", "p_raw") != "p_raw":
        raise EnsembleError("ensemble.output yalnız p_raw ola bilər")
    items = spec.get("components") or []
    if not items:
        raise EnsembleError("ensemble.components boşdur")
    names = [i.get("name") for i in items]
    if len(set(names)) != len(names):
        raise EnsembleError("komponent adları təkrarlanır")
    comps = []
    for i in items:
        try:
            model = force_cpu(joblib.load(_inside(root, i["path"])))
            fn = i.get("feature_names_path")
            fnames = json.loads(_inside(root, fn).read_text()) if fn else None
        except (OSError, ValueError, KeyError) as e:
            raise EnsembleError(f"komponent {i.get('name')!r} yüklənmədi: {e}") from e
        comps.append(Component(i["name"], i.get("algorithm", "unknown"), model, i.get("weight"), fnames))
    if typ == "weighted":
        if any(c.weight is None for c in comps) or abs(sum(c.weight for c in comps) - 1.0) > 1e-6:
            raise EnsembleError("weighted: hər komponentin weight-i olmalı və cəmi 1 olmalıdır")
    meta_model = None
    if typ == "stack":
        if not spec.get("meta_model"):
            raise EnsembleError("stack: meta_model göstərilməyib")
        try:
            meta_model = joblib.load(_inside(root, spec["meta_model"]))
        except OSError as e:
            raise EnsembleError(f"meta_model yüklənmədi: {e}") from e
    pre = None
    if (root / "preprocessor.joblib").exists():
        pre = joblib.load(root / "preprocessor.joblib")
    elif not all(c.is_pipeline for c in comps):
        raise EnsembleError("preprocessor.joblib yoxdur, amma komponentlər Pipeline deyil")
    shap_c = meta.get("shap_component")
    if shap_c is not None and shap_c not in names:
        raise EnsembleError(f"shap_component {shap_c!r} komponentlər arasında yoxdur")
    shap_c = shap_c or _default_shap_component(typ, comps, meta_model)
    return EnsembleModel(typ, comps, pre, meta_model, shap_c)
