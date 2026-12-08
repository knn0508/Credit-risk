"""Display-layer labels for calibrated risk bands (Low / Medium / High).

Internal enum values in the API, model bundle, risk_policy.json, reports, and
tests remain ``Low``, ``Medium``, and ``High``. Display labels are for UI text
only: decision support, never automatic approval or rejection ("needs review"
indicates manual review by a credit specialist, never a rejection).
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Iterable, Mapping

from .risk_bands import HIGH, LOW, MEDIUM

BAND_LABELS: Mapping[str, str] = MappingProxyType(
    {
        LOW: "unrisky",
        MEDIUM: "needs review",
        HIGH: "risky",
    }
)


def label(band: str) -> str:
    """Map an internal risk band ('Low'|'Medium'|'High') to its UI display label."""
    if not isinstance(band, str) or band not in BAND_LABELS:
        raise ValueError(
            f"Unknown risk band {band!r}; expected one of {tuple(BAND_LABELS)}"
        )
    return BAND_LABELS[band]


def labels(bands: Iterable[str]) -> list[str]:
    """Vectorised helper: ``label()`` applied to an iterable of internal bands."""
    return [label(b) for b in bands]
