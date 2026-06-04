from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from geo_forensics.io import relpath
from geo_forensics.labels import compute_confidence, threshold_label
from geo_forensics.types import ModuleResult, unavailable_result
from geo_forensics.visualization.lighting_overlay import save_lighting_overlays


def predict_lighting_geometry(
    image_path: Path,
    output_dir: Path | None = None,
    render_size: int = 768,
    save_debug_overlays: bool = False,
) -> ModuleResult:
    try:
        analysis = analyze_lighting_geometry(image_path, render_size=render_size)
    except Exception as exc:
        return unavailable_result("error", notes=[str(exc)])

    overlay_paths: list[str] = []
    if output_dir is not None and save_debug_overlays:
        paths = save_lighting_overlays(image_path, analysis, output_dir / "overlays", render_size=render_size)
        overlay_paths = [relpath(path) or str(path) for path in paths]

    fake_probability = analysis["fake_probability"]
    confidence = "low"
    if analysis["source_area_ratio"] > 0.02 and analysis["gradient_samples"] > 100:
        confidence = compute_confidence(fake_probability, 1)

    return ModuleResult(
        available=True,
        status="ok",
        checkpoint=None,
        score=fake_probability,
        fake_probability=fake_probability,
        real_probability=1.0 - fake_probability,
        label=threshold_label(fake_probability),
        confidence=confidence,
        feature_extractor="luminance_gradient_window_heuristic",
        feature_summary={
            "estimated_source_center_xy": [round(v, 1) for v in analysis["source_center"]],
            "estimated_source_bbox_xyxy": [int(v) for v in analysis["source_bbox"]],
            "source_area_ratio": round(analysis["source_area_ratio"], 4),
            "median_gradient_alignment": round(analysis["median_alignment"], 4),
            "mean_gradient_alignment": round(analysis["mean_alignment"], 4),
            "opposite_gradient_fraction": round(analysis["opposite_gradient_fraction"], 4),
            "gradient_samples": int(analysis["gradient_samples"]),
            "cue": "Compares local luminance gradients with direction toward the brightest window-like source.",
        },
        overlays=overlay_paths,
        notes=[
            "Heuristic diagnostic only: it does not reconstruct 3D geometry or replace manual object/shadow masks.",
            "In lighting_vectors.png, green arrows point toward the estimated bright source; cyan/red arrows show observed luminance gradients; red marks local disagreement.",
            "In lighting_alignment.png, green means aligned with the source direction, red means opposing gradients, yellow marks the estimated source.",
        ],
    )


def analyze_lighting_geometry(image_path: Path, render_size: int = 768) -> dict[str, Any]:
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")
    image_bgr = cv2.resize(image_bgr, (render_size, render_size), interpolation=cv2.INTER_AREA)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    smooth = cv2.GaussianBlur(gray, (0, 0), 8.0)

    source_mask, source_center, source_bbox, source_area_ratio = _estimate_bright_source(smooth)
    alignment_map, stats, vectors = _gradient_alignment(smooth, gray, source_mask, source_center)

    fake_probability = _score_lighting_inconsistency(stats["median_alignment"], source_area_ratio, stats["gradient_samples"])
    return {
        "image_rgb": image_rgb,
        "source_mask": source_mask,
        "source_center": source_center,
        "source_bbox": source_bbox,
        "source_area_ratio": source_area_ratio,
        "alignment_map": alignment_map,
        "vectors": vectors,
        "fake_probability": fake_probability,
        **stats,
    }


def _estimate_bright_source(smooth_gray: np.ndarray) -> tuple[np.ndarray, tuple[float, float], tuple[int, int, int, int], float]:
    threshold = max(185.0, float(np.percentile(smooth_gray, 94)))
    mask = (smooth_gray >= threshold).astype("uint8")
    kernel = np.ones((9, 9), dtype="uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    height, width = smooth_gray.shape
    min_area = int(width * height * 0.003)
    best_index = 0
    best_score = -1.0
    for index in range(1, count):
        area = float(stats[index, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        cx, cy = centroids[index]
        edge_bonus = max(cx / width, 1.0 - cx / width, cy / height, 1.0 - cy / height)
        score = area * (1.0 + 0.35 * edge_bonus)
        if score > best_score:
            best_score = score
            best_index = index
    if best_index == 0:
        y, x = np.unravel_index(int(np.argmax(smooth_gray)), smooth_gray.shape)
        source_mask = np.zeros_like(mask)
        source_mask[max(0, y - 24) : min(height, y + 24), max(0, x - 24) : min(width, x + 24)] = 1
        return source_mask, (float(x), float(y)), (max(0, x - 24), max(0, y - 24), min(width - 1, x + 24), min(height - 1, y + 24)), float(source_mask.mean())

    source_mask = (labels == best_index).astype("uint8")
    x = int(stats[best_index, cv2.CC_STAT_LEFT])
    y = int(stats[best_index, cv2.CC_STAT_TOP])
    w = int(stats[best_index, cv2.CC_STAT_WIDTH])
    h = int(stats[best_index, cv2.CC_STAT_HEIGHT])
    cx, cy = centroids[best_index]
    return source_mask, (float(cx), float(cy)), (x, y, x + w, y + h), float(source_mask.mean())


def _gradient_alignment(
    smooth_gray: np.ndarray,
    raw_gray: np.ndarray,
    source_mask: np.ndarray,
    source_center: tuple[float, float],
) -> tuple[np.ndarray, dict[str, float], list[dict[str, float]]]:
    gx = cv2.Sobel(smooth_gray, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(smooth_gray, cv2.CV_32F, 0, 1, ksize=5)
    mag = np.hypot(gx, gy)
    height, width = smooth_gray.shape
    yy, xx = np.mgrid[:height, :width]
    sx, sy = source_center
    vx = sx - xx
    vy = sy - yy
    vnorm = np.hypot(vx, vy) + 1e-6
    gnorm = mag + 1e-6
    alignment = ((gx * vx + gy * vy) / (gnorm * vnorm)).clip(-1.0, 1.0)
    valid = (
        (mag > np.percentile(mag, 70))
        & (source_mask == 0)
        & (raw_gray > 35)
        & (raw_gray < 245)
    )
    values = alignment[valid]
    if values.size == 0:
        stats = {
            "median_alignment": 0.0,
            "mean_alignment": 0.0,
            "opposite_gradient_fraction": 1.0,
            "gradient_samples": 0,
        }
    else:
        stats = {
            "median_alignment": float(np.median(values)),
            "mean_alignment": float(np.mean(values)),
            "opposite_gradient_fraction": float(np.mean(values < 0.0)),
            "gradient_samples": int(values.size),
        }
    vectors = _sample_vectors(gx, gy, mag, alignment, valid, source_center)
    return alignment.astype(np.float32), stats, vectors


def _sample_vectors(
    gx: np.ndarray,
    gy: np.ndarray,
    mag: np.ndarray,
    alignment: np.ndarray,
    valid: np.ndarray,
    source_center: tuple[float, float],
    stride: int = 72,
) -> list[dict[str, float]]:
    height, width = mag.shape
    sx, sy = source_center
    vectors: list[dict[str, float]] = []
    for y in range(stride // 2, height, stride):
        for x in range(stride // 2, width, stride):
            y1 = max(0, y - stride // 3)
            y2 = min(height, y + stride // 3)
            x1 = max(0, x - stride // 3)
            x2 = min(width, x + stride // 3)
            local_valid = valid[y1:y2, x1:x2]
            if local_valid.sum() < 20:
                continue
            local_mag = mag[y1:y2, x1:x2]
            local_index = np.unravel_index(int(np.argmax(local_mag * local_valid)), local_mag.shape)
            py = y1 + local_index[0]
            px = x1 + local_index[1]
            gnorm = max(float(mag[py, px]), 1e-6)
            vx = sx - px
            vy = sy - py
            vnorm = max((vx * vx + vy * vy) ** 0.5, 1e-6)
            length = stride * 0.34
            vectors.append(
                {
                    "x": float(px),
                    "y": float(py),
                    "expected_x": float(vx / vnorm * length),
                    "expected_y": float(vy / vnorm * length),
                    "gradient_x": float(gx[py, px] / gnorm * length),
                    "gradient_y": float(gy[py, px] / gnorm * length),
                    "agreement": float(alignment[py, px]),
                }
            )
    return vectors


def _score_lighting_inconsistency(median_alignment: float, source_area_ratio: float, gradient_samples: int) -> float:
    if gradient_samples < 100 or source_area_ratio < 0.003:
        return 0.5
    score = (0.40 - median_alignment) / 0.36
    return float(np.clip(score, 0.05, 0.95))
