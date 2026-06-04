from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ModuleResult:
    available: bool
    status: str
    checkpoint: str | None = None
    score: float | None = None
    fake_probability: float | None = None
    real_probability: float | None = None
    label: str = "unavailable"
    confidence: str = "none"
    feature_extractor: str | None = None
    feature_summary: dict[str, Any] = field(default_factory=dict)
    overlays: list[str] = field(default_factory=list)
    overlay_urls: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def not_requested_result() -> ModuleResult:
    return ModuleResult(available=False, status="not_requested")


def unavailable_result(
    status: str,
    checkpoint: str | None = None,
    notes: list[str] | None = None,
    feature_extractor: str | None = None,
    feature_summary: dict[str, Any] | None = None,
    overlays: list[str] | None = None,
) -> ModuleResult:
    return ModuleResult(
        available=False,
        status=status,
        checkpoint=checkpoint,
        feature_extractor=feature_extractor,
        feature_summary=feature_summary or {},
        overlays=overlays or [],
        notes=notes or [],
    )

