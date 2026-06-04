from __future__ import annotations

import numpy as np


class FeatureExtractorUnavailable(RuntimeError):
    pass


def extract_lines(gray_image: np.ndarray) -> tuple[np.ndarray, dict]:
    """Best-effort DeepLSD adapter.

    DeepLSD has a few installation patterns; for this MVP we avoid guessing model
    weights and fail clearly so the caller can use OpenCV LSD.
    """

    try:
        import deeplsd  # noqa: F401
    except Exception as exc:
        raise FeatureExtractorUnavailable("DeepLSD is not installed. Falling back to OpenCV LSD.") from exc

    raise FeatureExtractorUnavailable(
        "DeepLSD import succeeded, but automatic model configuration is not implemented. "
        "Use --line-extractor opencv or configure DeepLSD manually."
    )

