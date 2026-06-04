from __future__ import annotations


def threshold_label(fake_probability: float | None) -> str:
    if fake_probability is None:
        return "unavailable"
    if fake_probability >= 0.70:
        return "ai"
    if fake_probability <= 0.30:
        return "real"
    return "uncertain"


def compute_confidence(fake_probability: float | None, num_available_modules: int = 1) -> str:
    if fake_probability is None:
        return "none"
    margin = abs(fake_probability - 0.5)
    if margin >= 0.35 and num_available_modules >= 2:
        return "high"
    if margin >= 0.20:
        return "medium"
    if margin >= 0.10:
        return "low"
    return "very_low"

