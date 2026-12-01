"""Bundle yükləmə — docs/contracts/model-bundle.md. Band qaydası src/evaluation/risk_bands.py-dadır (05)."""
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import joblib

from api.ensemble import EnsembleError, EnsembleModel, force_cpu, load_ensemble


class ExplainUnavailable(Exception):
    """İzah qurula bilmir (→ 503)."""


class BundleError(Exception):
    """Bundle yoxdur, natamamdır və ya təsdiqsizdir (→ 503)."""


@dataclass
class Bundle:
    model: Any
    calibrator: Optional[Any]
    feature_names: list[str]
    metadata: dict
    risk_policy: dict
    dev_mode: bool
    path: Optional[Path] = None
    _explainer: Any = None
    _dtypes: Any = None
    ensemble: Optional[EnsembleModel] = None

    def ref_dtypes(self) -> dict:
        """background.parquet-dən sütun dtype-ları (train/inference eyni tiplər); yoxdursa {}."""
        if self._dtypes is None:
            self._dtypes = {}
            if self.path and (self.path / "background.parquet").exists():
                import pandas as pd
                bg = pd.read_parquet(self.path / "background.parquet")
                self._dtypes = {c: bg[c].dtype for c in bg.columns}
        return self._dtypes

    def explainer(self):
        """Lazy ShapExplainer (src/explainability, 05). background.parquet yoxdursa/uyğunsuzdursa ExplainUnavailable."""
        if self._explainer is None:
            self._explainer = _build_explainer(self)
        return self._explainer

    @property
    def warnings(self) -> list[str]:
        # açar yoxdur ≠ açar boş siyahıdır
        w = []
        if "excluded_protected_features" not in self.metadata:
            w.append("excluded_protected_features metadata-da yoxdur")
        if self.risk_policy.get("business_approval") == "pending":
            w.append("Risk bandı hədləri fərziyyədir: biznes təsdiqi yoxdur")
        return w

    @property
    def use_calibrator(self) -> bool:
        """Calibrator yalnız fayl VAR və metadata.calibrated==true olanda tətbiq olunur (decision 01, 2026-11-24)."""
        return self.calibrator is not None and self.metadata.get("calibrated") is True


def load_bundle(path: str | os.PathLike, allow_dev: bool = False) -> Bundle:
    p = Path(path)
    try:
        meta = json.loads((p / "metadata.json").read_text())
        names = json.loads((p / "feature_names.json").read_text())
        policy = json.loads((p / "risk_policy.json").read_text())
        ens = load_ensemble(p, meta) if "ensemble" in meta else None  # açar yoxdursa köhnə tək-model bundle
        model = ens if ens is not None else force_cpu(joblib.load(p / "model.joblib"))
    except (OSError, ValueError, EnsembleError) as e:
        raise BundleError(f"bundle oxunmadı: {p}: {e}") from e
    cal_path = p / "calibrator.joblib"
    calibrator = joblib.load(cal_path) if cal_path.exists() else None

    if meta.get("feature_count") != len(names):
        raise BundleError("feature_names və metadata.feature_count uyğun deyil")
    approved = meta.get("validation_status") == "approved"
    if approved and "excluded_protected_features" not in meta:
        raise BundleError("təsdiqli bundle-da excluded_protected_features açarı yoxdur")
    if not approved and not allow_dev:
        raise BundleError(
            f"bundle təsdiqsizdir (status={meta.get('validation_status')}); DEV rejimi söndürülüb")
    return Bundle(model, calibrator, names, meta, policy, dev_mode=not approved, path=p, ensemble=ens)


def _build_explainer(b: Bundle):
    import pandas as pd
    from src.explainability.shap_explainer import ShapExplainer, load_display_names
    bg_path = b.path / "background.parquet" if b.path else None
    if bg_path is None or not bg_path.exists():
        raise ExplainUnavailable("bundle-da background.parquet yoxdur")
    bg = pd.read_parquet(bg_path)
    if list(bg.columns) != b.feature_names:
        raise ExplainUnavailable("background sütunları feature_names ilə uyğun deyil")
    try:
        model = b.model
        if b.ensemble is not None:  # izah shap_component-ə görədir, bütün ansambla yox (decisions/0006)
            if b.ensemble.shap_component is None:
                raise ExplainUnavailable("ensemble-də tree komponent / shap_component yoxdur")
            model = b.ensemble.shap_pipeline()
        return ShapExplainer(model, bg, load_display_names())
    except EnsembleError as e:
        raise ExplainUnavailable(str(e)) from e
    except (KeyError, AttributeError, ValueError) as e:
        raise ExplainUnavailable(f"model izah üçün uyğun deyil: {type(e).__name__}") from e
