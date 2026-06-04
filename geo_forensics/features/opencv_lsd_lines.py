from __future__ import annotations

import numpy as np


class FeatureExtractorUnavailable(RuntimeError):
    pass


def extract_lines(gray_image: np.ndarray) -> tuple[np.ndarray, dict]:
    try:
        import cv2
    except Exception as exc:
        raise FeatureExtractorUnavailable("OpenCV is not installed.") from exc

    if not hasattr(cv2, "createLineSegmentDetector"):
        raise FeatureExtractorUnavailable("This OpenCV build does not include createLineSegmentDetector().")

    detector = cv2.createLineSegmentDetector()
    detected = detector.detect(gray_image)
    lines = detected[0]
    if lines is None:
        return np.zeros((0, 4), dtype=np.float32), {"extractor": "opencv_lsd_fallback", "raw_count": 0}
    lines = np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    return lines, {"extractor": "opencv_lsd_fallback", "raw_count": int(lines.shape[0])}

