from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class MeaningfulLineSet:
    lines: np.ndarray
    display_lines: np.ndarray
    light_shadow_lines: np.ndarray
    foreground_boxes: list[tuple[float, float, float, float]]
    meta: dict[str, Any]


def extract_room_structure_lines(image_bgr: np.ndarray, max_lines: int = 100) -> MeaningfulLineSet:
    height, width = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    enhanced_variants = enhance_variants_for_long_edges(gray)
    foreground_boxes = detect_foreground_boxes(image_bgr, gray)
    foreground_mask = None
    framed_occlusion_boxes = detect_axis_aligned_framed_regions(gray)
    light_framed_occlusion_boxes = detect_axis_aligned_framed_regions(
        gray,
        min_panel_width_fraction=0.10,
        min_panel_height_fraction=0.10,
        max_boxes=8,
    )
    occlusion_boxes = foreground_boxes + framed_occlusion_boxes
    raw_lines = detect_candidate_lines_from_variants(enhanced_variants)
    soft_room_boundary_lines = detect_soft_room_boundary_candidates(image_bgr, gray, foreground_boxes)
    raw_lines = concatenate_line_sets(raw_lines, soft_room_boundary_lines)
    illumination_candidates = detect_illumination_boundary_candidates(image_bgr, gray)
    light_candidate_lines = concatenate_line_sets(raw_lines, illumination_candidates)
    scored = score_room_lines(
        raw_lines,
        gray,
        foreground_boxes,
        strict_occlusion_boxes=framed_occlusion_boxes,
        image_bgr=image_bgr,
        foreground_mask=foreground_mask,
    )
    if scored.size == 0:
        empty = np.zeros((0, 4), dtype=np.float32)
        light_shadow_lines = select_light_shadow_lines(
            light_candidate_lines,
            image_bgr,
            gray,
            foreground_boxes,
            empty,
            strict_occlusion_boxes=light_framed_occlusion_boxes,
            foreground_mask=foreground_mask,
        )
        display_lines = remove_lines_near_light_boundaries(empty, light_shadow_lines, width, height)
        return MeaningfulLineSet(
            lines=empty,
            display_lines=display_lines,
            light_shadow_lines=light_shadow_lines,
            foreground_boxes=foreground_boxes,
            meta={
                "raw_lines": int(raw_lines.shape[0]),
                "soft_room_boundary_lines": int(soft_room_boundary_lines.shape[0]),
                "illumination_candidate_lines": int(illumination_candidates.shape[0]),
                "filtered_lines": 0,
                "merged_lines": 0,
                "display_lines": int(display_lines.shape[0]),
                "light_shadow_lines": int(light_shadow_lines.shape[0]),
                "foreground_boxes": len(foreground_boxes),
                "foreground_mask_fraction": None if foreground_mask is None else float(foreground_mask.mean()),
                "framed_occlusion_boxes": len(framed_occlusion_boxes),
                "light_framed_occlusion_boxes": len(light_framed_occlusion_boxes),
                "enhancement_variants": len(enhanced_variants),
            },
        )

    merged = merge_collinear_lines(scored[:, :4], width, height)
    merged_scores = score_room_lines(
        merged,
        gray,
        foreground_boxes,
        strict_occlusion_boxes=framed_occlusion_boxes,
        image_bgr=image_bgr,
        foreground_mask=foreground_mask,
    )
    if merged_scores.size:
        order = np.argsort(-merged_scores[:, 4])
        lines = merged_scores[order[:max_lines], :4].astype(np.float32)
        display_lines = select_display_lines(merged_scores, gray, occlusion_boxes, foreground_mask=foreground_mask)
        lines, display_lines, short_foreground_contours = suppress_short_foreground_contour_evidence(
            lines,
            display_lines,
            foreground_boxes,
            width,
            height,
            soft_room_boundary_lines.shape[0],
        )
    else:
        lines = np.zeros((0, 4), dtype=np.float32)
        display_lines = lines
        short_foreground_contours = False
    light_shadow_lines = select_light_shadow_lines(
        light_candidate_lines,
        image_bgr,
        gray,
        foreground_boxes,
        display_lines,
        strict_occlusion_boxes=light_framed_occlusion_boxes,
        foreground_mask=foreground_mask,
    )
    display_lines = remove_lines_near_light_boundaries(display_lines, light_shadow_lines, width, height)

    return MeaningfulLineSet(
        lines=lines,
        display_lines=display_lines,
        light_shadow_lines=light_shadow_lines,
        foreground_boxes=foreground_boxes,
        meta={
            "raw_lines": int(raw_lines.shape[0]),
            "soft_room_boundary_lines": int(soft_room_boundary_lines.shape[0]),
            "illumination_candidate_lines": int(illumination_candidates.shape[0]),
            "filtered_lines": int(scored.shape[0]),
            "merged_lines": int(merged.shape[0]),
            "display_lines": int(display_lines.shape[0]),
            "light_shadow_lines": int(light_shadow_lines.shape[0]),
            "foreground_boxes": len(foreground_boxes),
            "foreground_mask_fraction": None if foreground_mask is None else float(foreground_mask.mean()),
            "framed_occlusion_boxes": len(framed_occlusion_boxes),
            "light_framed_occlusion_boxes": len(light_framed_occlusion_boxes),
            "enhancement_variants": len(enhanced_variants),
            "line_filter": "enhanced_room_structure_v2",
            "short_foreground_contour_scene": bool(short_foreground_contours),
        },
    )


def enhance_variants_for_long_edges(gray: np.ndarray) -> list[np.ndarray]:
    base = enhance_for_long_edges(gray)
    gray_float = np.clip(gray.astype(np.float32) / 255.0, 0.0, 1.0)

    shadow_lift = np.power(gray_float, 0.48)
    shadow_lift = np.clip(shadow_lift * 255.0, 0, 255).astype("uint8")
    shadow_lift = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(6, 6)).apply(shadow_lift)
    shadow_lift = cv2.addWeighted(shadow_lift, 1.25, cv2.GaussianBlur(shadow_lift, (3, 3), 0), -0.25, 0)

    bright_detail = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(12, 12)).apply(gray)
    bright_detail = cv2.bilateralFilter(bright_detail, 5, 28, 28)

    variants: list[np.ndarray] = []
    for variant in (base, shadow_lift, bright_detail):
        if not any(float(np.mean(np.abs(variant.astype(np.int16) - existing.astype(np.int16)))) < 2.0 for existing in variants):
            variants.append(variant)
    return variants


def enhance_for_long_edges(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8)).apply(gray)
    gamma = np.power(np.clip(clahe.astype(np.float32) / 255.0, 0.0, 1.0), 0.72)
    boosted = np.clip(gamma * 255.0, 0, 255).astype("uint8")
    blurred = cv2.GaussianBlur(boosted, (3, 3), 0)
    return cv2.addWeighted(boosted, 1.35, blurred, -0.35, 0)


def detect_candidate_lines_from_variants(enhanced_variants: list[np.ndarray]) -> np.ndarray:
    candidates = [detect_candidate_lines(variant) for variant in enhanced_variants]
    candidates = [lines for lines in candidates if lines.size]
    if not candidates:
        return np.zeros((0, 4), dtype=np.float32)
    return np.concatenate(candidates, axis=0).astype(np.float32)


def concatenate_line_sets(*sets: np.ndarray) -> np.ndarray:
    lines = [np.asarray(item, dtype=np.float32).reshape(-1, 4) for item in sets if item.size]
    if not lines:
        return np.zeros((0, 4), dtype=np.float32)
    return np.concatenate(lines, axis=0).astype(np.float32)


def detect_candidate_lines(enhanced_gray: np.ndarray) -> np.ndarray:
    height, width = enhanced_gray.shape
    candidates: list[np.ndarray] = []

    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lsd = detector.detect(enhanced_gray)[0]
    if lsd is not None:
        candidates.append(np.asarray(lsd, dtype=np.float32).reshape(-1, 4))

    median = float(np.median(enhanced_gray))
    low = int(max(20, 0.58 * median))
    high = int(min(220, max(70, 1.55 * median)))
    edges = cv2.Canny(enhanced_gray, low, high, L2gradient=True)
    close_kernel = np.ones((3, 3), dtype="uint8")
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close_kernel)
    hough = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=max(34, int(0.03 * min(width, height))),
        minLineLength=max(34, int(0.035 * min(width, height))),
        maxLineGap=max(12, int(0.018 * max(width, height))),
    )
    if hough is not None:
        candidates.append(np.asarray(hough, dtype=np.float32).reshape(-1, 4))

    if not candidates:
        return np.zeros((0, 4), dtype=np.float32)
    lines = np.concatenate(candidates, axis=0).astype(np.float32)
    finite = np.isfinite(lines).all(axis=1)
    lines = lines[finite]
    lines[:, [0, 2]] = np.clip(lines[:, [0, 2]], 0, width - 1)
    lines[:, [1, 3]] = np.clip(lines[:, [1, 3]], 0, height - 1)
    return lines


def detect_illumination_boundary_candidates(image_bgr: np.ndarray, gray: np.ndarray) -> np.ndarray:
    height, width = gray.shape
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    luma = lab[:, :, 0]
    base = cv2.bilateralFilter(luma, 9, 42, 42)
    base = cv2.GaussianBlur(base, (5, 5), 0)
    candidates: list[np.ndarray] = []

    grad_x = cv2.Sobel(base, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(base, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(grad_x, grad_y)
    high = int(np.clip(np.percentile(grad, 91), 34, 150))
    low = int(max(12, 0.45 * high))
    edges = cv2.Canny(base, low, high, L2gradient=True)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), dtype="uint8"))
    hough_edges = hough_lines_from_binary(edges, width, height, min_length_fraction=0.10, threshold_fraction=0.032)
    if hough_edges.size:
        candidates.append(hough_edges)

    for quantile in (32, 42, 50, 58, 68):
        threshold = float(np.percentile(base, quantile))
        mask = np.where(base >= threshold, 255, 0).astype("uint8")
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), dtype="uint8"))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((13, 13), dtype="uint8"))
        boundary = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((7, 7), dtype="uint8"))
        hough = hough_lines_from_binary(boundary, width, height, min_length_fraction=0.12, threshold_fraction=0.040)
        if hough.size:
            candidates.append(hough)

    return concatenate_line_sets(*candidates)


def detect_soft_room_boundary_candidates(
    image_bgr: np.ndarray,
    gray: np.ndarray,
    foreground_boxes: list[tuple[float, float, float, float]],
    max_lines: int = 8,
) -> np.ndarray:
    """Find broad, low-contrast ceiling/wall boundaries in the background.

    Ordinary LSD/Canny prefers sharp edges. In portraits, a useful room line can
    be a soft lit band behind the subject; this detector only searches the upper
    background and clips candidates around foreground boxes, so hair and fabric
    strokes are not promoted as room geometry.
    """
    height, width = gray.shape
    diag = float(np.hypot(width, height))
    image_area = float(width * height)
    has_large_foreground = any((x2 - x1) * (y2 - y1) >= 0.12 * image_area for x1, y1, x2, y2 in foreground_boxes)
    if not has_large_foreground:
        return np.zeros((0, 4), dtype=np.float32)
    clahe = cv2.createCLAHE(clipLimit=3.2, tileGridSize=(8, 8)).apply(gray)
    variants = [
        clahe,
        cv2.GaussianBlur(clahe, (5, 5), 0),
    ]
    ranked: list[tuple[float, np.ndarray]] = []
    top_mask = np.zeros_like(gray, dtype="uint8")
    top_mask[: int(0.34 * height), :] = 255

    def collect_candidates(relaxed: bool) -> None:
        hough_threshold = max(16 if relaxed else 24, int((0.012 if relaxed else 0.018) * min(width, height)))
        min_hough_length = max(95 if relaxed else 115, int((0.055 if relaxed else 0.070) * diag))
        max_hough_gap = max(46 if relaxed else 38, int((0.065 if relaxed else 0.052) * diag))
        min_visible_length = max(110.0 if relaxed else 125.0, (0.060 if relaxed else 0.070) * diag)
        min_support = 0.16 if relaxed else 0.18
        canny_pairs = ((8, 24), (10, 30), (12, 36), (16, 48), (20, 60)) if relaxed else ((12, 36), (16, 48), (20, 60))
        for base in variants:
            for low, high in canny_pairs:
                collect_candidates_from_edges(
                    base,
                    low,
                    high,
                    hough_threshold,
                    min_hough_length,
                    max_hough_gap,
                    min_visible_length,
                    min_support,
                )

    def collect_candidates_from_edges(
        base: np.ndarray,
        low: int,
        high: int,
        hough_threshold: int,
        min_hough_length: int,
        max_hough_gap: int,
        min_visible_length: float,
        min_support: float,
    ) -> None:
            edges = cv2.Canny(base, low, high, L2gradient=True)
            edges = cv2.bitwise_and(edges, top_mask)
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), dtype="uint8"))
            hough = cv2.HoughLinesP(
                edges,
                rho=1,
                theta=np.pi / 180,
                threshold=hough_threshold,
                minLineLength=min_hough_length,
                maxLineGap=max_hough_gap,
            )
            if hough is None:
                return
            for line in np.asarray(hough, dtype=np.float32).reshape(-1, 4):
                x1, y1, x2, y2 = [float(v) for v in line]
                length = float(np.hypot(x2 - x1, y2 - y1))
                if length < max(130.0, 0.075 * diag):
                    continue
                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)
                angle = abs(float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))) % 180.0
                shallow_angle = min(angle, abs(angle - 180.0))
                if shallow_angle < 8.0 or shallow_angle > 35.0:
                    continue
                if cy > 0.30 * height or min(y1, y2) <= 0.035 * height or max(y1, y2) <= 0.085 * height:
                    continue
                if is_blue_cyan_annotation_line(image_bgr, line, min_hit_fraction=0.12):
                    continue
                visible_segments = split_line_outside_foreground(line, foreground_boxes, min_length=min_visible_length)
                for segment in visible_segments:
                    segment = extend_background_line_segment(
                        segment,
                        foreground_boxes,
                        width,
                        height,
                        max_extension=max(70.0, 0.070 * diag),
                    )
                    sx1, sy1, sx2, sy2 = [float(v) for v in segment]
                    segment_length = float(np.hypot(sx2 - sx1, sy2 - sy1))
                    if segment_length < min_visible_length:
                        continue
                    scx = 0.5 * (sx1 + sx2)
                    scy = 0.5 * (sy1 + sy2)
                    if scy > 0.32 * height or min(sy1, sy2) <= 0.035 * height:
                        continue
                    if scx > 0.72 * width and segment_length < 0.12 * diag:
                        continue
                    foreground_fraction = effective_foreground_fraction(segment, foreground_boxes, None)
                    if foreground_fraction > 0.04:
                        continue
                    contrast, support = line_normal_contrast_stats(gray, segment)
                    luminance_delta, chroma_delta = line_luminance_chroma_delta(image_bgr, segment)
                    if support < min_support and contrast < 4.0:
                        continue
                    if max(contrast, luminance_delta) < 2.2:
                        continue
                    if chroma_delta > max(20.0, luminance_delta * 3.5):
                        continue
                    if scx > 0.54 * width and segment_length < 0.16 * diag:
                        continue
                    top_left_bonus = 1.35 if scx <= 0.45 * width else 1.0
                    upper_band_bonus = 1.20 if scy <= 0.17 * height else 0.88
                    score = (
                        segment_length
                        * (1.0 + min(0.8, max(contrast, luminance_delta) / 18.0))
                        * top_left_bonus
                        * upper_band_bonus
                    )
                    ranked.append((float(score), segment.astype(np.float32)))

    collect_candidates(relaxed=False)
    selected = suppress_soft_room_boundary_duplicates(ranked, width, height) if ranked else []
    if len(selected) < min(max_lines, 4):
        collect_candidates(relaxed=True)

    if not ranked:
        return np.zeros((0, 4), dtype=np.float32)
    selected = suppress_soft_room_boundary_duplicates(ranked, width, height)
    selected = sorted(selected, key=lambda item: item[0], reverse=True)[:max_lines]
    return np.asarray([line for _score, line in selected], dtype=np.float32)


def suppress_soft_room_boundary_duplicates(
    scored_lines: list[tuple[float, np.ndarray]],
    width: int,
    height: int,
) -> list[tuple[float, np.ndarray]]:
    kept: list[tuple[float, np.ndarray]] = []
    diag = float(np.hypot(width, height))
    for score, line in sorted(scored_lines, key=lambda item: item[0], reverse=True):
        direction = line_direction(line)
        point = line[:2].astype(np.float32)
        normal = np.array([-direction[1], direction[0]], dtype=np.float32)
        duplicate = False
        for _kept_score, kept_line in kept:
            kept_direction = line_direction(kept_line)
            angle_delta = abs(float(direction[0] * kept_direction[1] - direction[1] * kept_direction[0]))
            if angle_delta > np.sin(np.deg2rad(13.0)):
                continue
            kept_point = kept_line[:2].astype(np.float32)
            distance = abs(float((kept_point - point) @ normal))
            if distance <= max(14.0, 0.008 * diag):
                duplicate = True
                break
        if not duplicate:
            kept.append((score, line.astype(np.float32)))
    return kept


def hough_lines_from_binary(
    binary: np.ndarray,
    width: int,
    height: int,
    min_length_fraction: float,
    threshold_fraction: float,
) -> np.ndarray:
    hough = cv2.HoughLinesP(
        binary,
        rho=1,
        theta=np.pi / 180,
        threshold=max(28, int(threshold_fraction * min(width, height))),
        minLineLength=max(70, int(min_length_fraction * min(width, height))),
        maxLineGap=max(18, int(0.035 * max(width, height))),
    )
    if hough is None:
        return np.zeros((0, 4), dtype=np.float32)
    lines = np.asarray(hough, dtype=np.float32).reshape(-1, 4)
    lines[:, [0, 2]] = np.clip(lines[:, [0, 2]], 0, width - 1)
    lines[:, [1, 3]] = np.clip(lines[:, [1, 3]], 0, height - 1)
    return lines


def detect_foreground_boxes(image_bgr: np.ndarray, gray: np.ndarray) -> list[tuple[float, float, float, float]]:
    height, width = gray.shape
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(max(80, width // 14), max(80, height // 14)))
    boxes: list[tuple[float, float, float, float]] = []
    image_area = float(width * height)
    face_items = [(int(x), int(y), int(w), int(h), (float(w) * float(h)) / image_area) for x, y, w, h in faces]
    dominant_face_area = max((item[4] for item in face_items), default=0.0)
    for x, y, w, h, area_fraction in face_items:
        if area_fraction < 0.025:
            continue
        if dominant_face_area >= 0.12 and area_fraction < 0.08:
            continue
        if area_fraction >= 0.12:
            x1 = max(0.0, x - 0.10 * w)
            x2 = min(float(width), x + w + 0.10 * w)
            y1 = max(0.0, y - 0.10 * h)
            y2 = min(float(height), y + h + 0.10 * h)
            lower_y = min(float(height), y + 0.45 * h)
            boxes.append(
                (
                    max(0.0, x - 0.25 * w),
                    max(0.0, y - 0.45 * h),
                    min(float(width), x + w + 0.15 * w),
                    min(float(height), y + 0.08 * h),
                )
            )
            boxes.append(
                (
                    max(0.0, x - 0.38 * w),
                    max(0.0, y - 0.08 * h),
                    min(float(width), x + 0.20 * w),
                    min(float(height), y + 0.70 * h),
                )
            )
            boxes.append(
                (
                    max(0.0, x + 0.72 * w),
                    max(0.0, y - 0.08 * h),
                    min(float(width), x + w + 0.22 * w),
                    min(float(height), y + 0.64 * h),
                )
            )
            boxes.append((0.12 * width, lower_y, 0.88 * width, float(height)))
        else:
            x1 = max(0.0, x - 0.25 * w)
            x2 = min(float(width), x + w + 0.25 * w)
            y1 = max(0.0, y - 0.25 * h)
            y2 = min(float(height), y + h + 0.65 * h)
        boxes.append((x1, y1, x2, y2))
    boxes.extend(detect_grabcut_foreground_boxes(image_bgr, existing_boxes=boxes))
    return boxes


def detect_axis_aligned_framed_regions(
    gray: np.ndarray,
    min_panel_width_fraction: float = 0.25,
    min_panel_height_fraction: float = 0.28,
    max_panel_width_fraction: float = 0.70,
    max_panel_height_fraction: float = 0.72,
    max_boxes: int = 3,
) -> list[tuple[float, float, float, float]]:
    height, width = gray.shape
    edges = cv2.Canny(gray, 50, 150, L2gradient=True)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), dtype="uint8"))
    hough = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=max(55, int(0.055 * min(width, height))),
        minLineLength=max(80, int(0.13 * min(width, height))),
        maxLineGap=max(8, int(0.012 * max(width, height))),
    )
    if hough is None:
        return []

    horizontals: list[tuple[float, float, float]] = []
    verticals: list[tuple[float, float, float]] = []
    for x1, y1, x2, y2 in np.asarray(hough, dtype=np.float32).reshape(-1, 4):
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length < max(80.0, 0.12 * min(width, height)):
            continue
        angle = abs(float(np.degrees(np.arctan2(dy, dx)))) % 180.0
        if min(angle, abs(angle - 180.0)) <= 3.5:
            horizontals.append((float((y1 + y2) * 0.5), float(min(x1, x2)), float(max(x1, x2))))
        elif abs(angle - 90.0) <= 3.5:
            verticals.append((float((x1 + x2) * 0.5), float(min(y1, y2)), float(max(y1, y2))))

    if len(horizontals) < 2 or len(verticals) < 2:
        return []

    boxes: list[tuple[float, float, float, float]] = []
    min_panel_w = min_panel_width_fraction * width
    min_panel_h = min_panel_height_fraction * height
    max_panel_w = max_panel_width_fraction * width
    max_panel_h = max_panel_height_fraction * height
    border_tol = max(10.0, 0.018 * max(width, height))
    edge_margin = 0.035
    for top_y, top_x1, top_x2 in horizontals:
        for bottom_y, bottom_x1, bottom_x2 in horizontals:
            if bottom_y <= top_y:
                continue
            panel_h = bottom_y - top_y
            if panel_h < min_panel_h or panel_h > max_panel_h:
                continue
            for left_x, left_y1, left_y2 in verticals:
                if abs(left_y1 - top_y) > border_tol or abs(left_y2 - bottom_y) > border_tol:
                    continue
                for right_x, right_y1, right_y2 in verticals:
                    if right_x <= left_x:
                        continue
                    panel_w = right_x - left_x
                    if panel_w < min_panel_w or panel_w > max_panel_w:
                        continue
                    if abs(right_y1 - top_y) > border_tol or abs(right_y2 - bottom_y) > border_tol:
                        continue
                    if top_x1 > left_x + border_tol or top_x2 < right_x - border_tol:
                        continue
                    if bottom_x1 > left_x + border_tol or bottom_x2 < right_x - border_tol:
                        continue
                    if left_x <= edge_margin * width or right_x >= (1.0 - edge_margin) * width:
                        continue
                    if top_y <= edge_margin * height or bottom_y >= (1.0 - edge_margin) * height:
                        continue
                    inset = max(3.0, min(0.018 * panel_w, 0.018 * panel_h))
                    boxes.append((left_x + inset, top_y + inset, right_x - inset, bottom_y - inset))

    if not boxes:
        return []

    boxes = sorted(boxes, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]), reverse=True)
    kept: list[tuple[float, float, float, float]] = []
    for box in boxes:
        if any(box_iou(box, kept_box) > 0.55 for kept_box in kept):
            continue
        kept.append(box)
        if len(kept) >= max_boxes:
            break
    return kept


def box_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def detect_grabcut_foreground_boxes(
    image_bgr: np.ndarray,
    existing_boxes: list[tuple[float, float, float, float]],
) -> list[tuple[float, float, float, float]]:
    height, width = image_bgr.shape[:2]
    if existing_boxes:
        large = [
            box
            for box in existing_boxes
            if (box[2] - box[0]) * (box[3] - box[1]) >= 0.18 * width * height
        ]
        if large:
            return []

    mask = np.zeros((height, width), np.uint8)
    margin_x = max(3, int(width * 0.06))
    margin_y = max(3, int(height * 0.08))
    rect = (margin_x, margin_y, max(2, width - 2 * margin_x), max(2, height - 2 * margin_y))
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.setRNGSeed(123)
        cv2.grabCut(image_bgr, mask, rect, bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
    except Exception:
        return []
    foreground = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype("uint8")
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((9, 9), dtype="uint8"), iterations=2)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(foreground, connectivity=8)
    boxes: list[tuple[float, float, float, float]] = []
    image_area = float(width * height)
    for idx in range(1, count):
        area = float(stats[idx, cv2.CC_STAT_AREA])
        area_fraction = area / image_area
        if area_fraction < 0.035 or area_fraction > 0.70:
            continue
        x = float(stats[idx, cv2.CC_STAT_LEFT])
        y = float(stats[idx, cv2.CC_STAT_TOP])
        w = float(stats[idx, cv2.CC_STAT_WIDTH])
        h = float(stats[idx, cv2.CC_STAT_HEIGHT])
        component_pixels = image_bgr[labels == idx]
        mean_saturation = 0.0
        if component_pixels.size:
            hsv_pixels = cv2.cvtColor(component_pixels.reshape(1, -1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
            mean_saturation = float(hsv_pixels[:, 1].mean())
        if w >= 0.60 * width and h >= 0.35 * height and mean_saturation < 35.0:
            continue
        if w >= 0.60 * width and area_fraction >= 0.18 and mean_saturation < 45.0:
            continue
        if x <= 0.03 * width and x + w >= 0.97 * width:
            continue
        if w >= 0.72 * width and h >= 0.42 * height:
            original_right = x + w
            x = max(x, 0.16 * width)
            right = min(original_right, 0.84 * width)
            w = max(1.0, right - x)
            y = max(y, 0.22 * height)
            h = max(1.0, float(stats[idx, cv2.CC_STAT_TOP]) + h - y)
        cx = x + 0.5 * w
        cy = y + 0.5 * h
        if mean_saturation < 45.0 and not (0.28 * width <= cx <= 0.72 * width):
            continue
        if w >= 0.45 * width and h >= 0.78 * height and mean_saturation < 55.0:
            continue
        if cy < 0.30 * height:
            continue
        if not (0.12 * width <= cx <= 0.88 * width or y + h >= 0.58 * height):
            continue
        broad_box = w >= 0.50 * width
        pad_x = 0.08 * w if broad_box else 0.10 * w
        pad_y = 0.12 * h if broad_box else 0.08 * h
        bx1 = max(0.0, x - pad_x)
        by1 = max(0.0, y - pad_y)
        bx2 = min(float(width), x + w + pad_x)
        by2 = min(float(height), y + h + pad_y)
        box_area_fraction = ((bx2 - bx1) * (by2 - by1)) / image_area
        if box_area_fraction >= 0.18 and by1 <= 0.16 * height and 0.18 * width <= cx <= 0.82 * width:
            by1 = max(0.0, by1 - 0.07 * height)
        if bx1 <= 0.02 * width and bx2 >= 0.98 * width and mean_saturation < 45.0:
            continue
        boxes.append((bx1, by1, bx2, by2))
    return boxes[:3]


def estimate_foreground_mask(
    image_bgr: np.ndarray,
    foreground_boxes: list[tuple[float, float, float, float]],
) -> np.ndarray | None:
    height, width = image_bgr.shape[:2]
    if not any((x2 - x1) * (y2 - y1) >= 0.12 * width * height for x1, y1, x2, y2 in foreground_boxes):
        return None

    mask = np.zeros((height, width), np.uint8)
    margin_x = max(3, int(width * 0.06))
    margin_y = max(3, int(height * 0.08))
    rect = (margin_x, margin_y, max(2, width - 2 * margin_x), max(2, height - 2 * margin_y))
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.setRNGSeed(123)
        cv2.grabCut(image_bgr, mask, rect, bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
    except Exception:
        return None
    foreground = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype("uint8")
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((9, 9), dtype="uint8"), iterations=2)
    foreground_fraction = float(foreground.mean())
    if foreground_fraction < 0.025 or foreground_fraction > 0.72:
        return None
    return foreground


def score_room_lines(
    lines: np.ndarray,
    gray: np.ndarray,
    foreground_boxes: list[tuple[float, float, float, float]],
    strict_occlusion_boxes: list[tuple[float, float, float, float]] | None = None,
    image_bgr: np.ndarray | None = None,
    foreground_mask: np.ndarray | None = None,
) -> np.ndarray:
    if lines.size == 0:
        return np.zeros((0, 5), dtype=np.float32)

    height, width = gray.shape
    diag = float(np.hypot(width, height))
    strict_occlusion_boxes = strict_occlusion_boxes or []
    has_large_foreground = any((x2 - x1) * (y2 - y1) >= 0.22 * width * height for x1, y1, x2, y2 in foreground_boxes)
    scored: list[list[float]] = []
    for line in np.asarray(lines, dtype=np.float32).reshape(-1, 4):
        x1, y1, x2, y2 = [float(v) for v in line]
        dx = x2 - x1
        dy = y2 - y1
        length = float(np.hypot(dx, dy))
        if length < max(28.0, 0.022 * diag):
            continue
        if image_bgr is not None and is_blue_cyan_annotation_line(image_bgr, line, min_hit_fraction=0.22):
            continue
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        angle = abs(float(np.degrees(np.arctan2(dy, dx)))) % 180.0
        near_horizontal = min(angle, abs(angle - 180.0)) <= 7.0
        near_vertical = abs(angle - 90.0) <= 8.0
        top_zone = cy <= 0.34 * height or max(y1, y2) <= 0.43 * height
        upper_edge_zone = min(y1, y2) <= 0.10 * height and cy <= 0.46 * height
        side_edge = (cx <= 0.20 * width) or (cx >= 0.78 * width)
        side_zone = side_edge and (cy <= 0.66 * height or near_vertical)
        side_vertical = side_edge and near_vertical
        floor_perspective_zone = (
            not has_large_foreground
            and cy >= 0.42 * height
            and not near_horizontal
            and not near_vertical
            and length >= 0.10 * diag
        )
        room_zone = top_zone or upper_edge_zone or side_zone or floor_perspective_zone
        if not room_zone:
            continue
        touches_frame = (
            min(x1, x2) <= 0.025 * width
            or max(x1, x2) >= 0.975 * width
            or min(y1, y2) <= 0.055 * height
            or max(y1, y2) >= 0.92 * height
        )
        if side_edge and not near_vertical and not near_horizontal and not touches_frame and cy > 0.18 * height:
            continue
        if top_zone and not side_edge and not upper_edge_zone and length < 0.10 * diag:
            continue
        foreground_fraction = effective_foreground_fraction(line, foreground_boxes, foreground_mask)
        strict_occlusion_fraction = sample_foreground_fraction(line, strict_occlusion_boxes)
        if strict_occlusion_fraction >= 0.52:
            continue
        if (
            has_large_foreground
            and top_zone
            and not side_edge
            and 0.20 * width <= cx <= 0.80 * width
            and not near_horizontal
            and foreground_fraction > 0.02
        ):
            visible_length = visible_line_length_outside_foreground(line, foreground_boxes)
            if visible_length < max(80.0, 0.060 * diag) or visible_length / max(length, 1e-6) < 0.18:
                continue
        if (
            has_large_foreground
            and top_zone
            and near_horizontal
            and not upper_edge_zone
            and 0.18 * width <= cx <= 0.82 * width
            and min(x1, x2) > 0.08 * width
            and max(x1, x2) < 0.92 * width
            and foreground_fraction > 0.02
        ):
            visible_length = visible_line_length_outside_foreground(line, foreground_boxes)
            if visible_length < max(80.0, 0.060 * diag) or visible_length / max(length, 1e-6) < 0.18:
                continue
        max_foreground_fraction = 0.10 if has_large_foreground else 0.24
        if foreground_fraction > max_foreground_fraction:
            visible_length = visible_line_length_outside_foreground(line, foreground_boxes)
            if visible_length < max(68.0, 0.060 * diag) or visible_length / max(length, 1e-6) < 0.12:
                continue
        if strict_occlusion_fraction > 0:
            visible_length = visible_line_length_outside_foreground(line, strict_occlusion_boxes)
            if visible_length < max(68.0, 0.060 * diag) or visible_length / max(length, 1e-6) < 0.28:
                continue
        if has_large_foreground and cy > 0.44 * height and not side_vertical:
            continue
        if has_large_foreground and side_edge and cy > 0.20 * height and min(y1, y2) > 0.14 * height and not near_vertical:
            continue
        if (
            has_large_foreground
            and side_edge
            and cy > 0.38 * height
            and min(y1, y2) > 0.22 * height
            and not (near_vertical and foreground_fraction <= 0.03 and length >= 0.11 * diag)
        ):
            continue
        contrast, contrast_support = line_normal_contrast_stats(gray, line)
        if contrast < 7.0 and length < 0.09 * diag:
            continue
        if contrast_support < 0.22 and length < 0.14 * diag:
            continue
        if image_bgr is not None and has_large_foreground and top_zone and not near_horizontal and not near_vertical:
            luminance_delta, chroma_delta = line_luminance_chroma_delta(image_bgr, line)
            if chroma_delta > 26.0 and luminance_delta < 50.0:
                continue
            if luminance_delta < 8.0 and chroma_delta > 14.0:
                continue
        zone_weight = 1.0 + (0.80 if top_zone else 0.0) + (0.55 if side_zone else 0.0)
        if upper_edge_zone:
            zone_weight += 0.45
        if floor_perspective_zone:
            zone_weight += 0.35
        orientation_weight = 1.0 + (0.20 if near_horizontal or near_vertical else 0.0)
        contrast_weight = 1.0 + min(1.0, contrast / 38.0)
        score = length * zone_weight * orientation_weight * contrast_weight * (1.0 - 0.85 * foreground_fraction)
        scored.append([x1, y1, x2, y2, float(score)])

    if not scored:
        return np.zeros((0, 5), dtype=np.float32)
    return np.asarray(scored, dtype=np.float32)


def suppress_short_foreground_contour_evidence(
    lines: np.ndarray,
    display_lines: np.ndarray,
    foreground_boxes: list[tuple[float, float, float, float]],
    width: int,
    height: int,
    soft_room_boundary_count: int,
) -> tuple[np.ndarray, np.ndarray, bool]:
    if lines.size == 0 or not foreground_boxes:
        return lines.astype(np.float32), display_lines.astype(np.float32), False
    if soft_room_boundary_count >= 2:
        return lines.astype(np.float32), display_lines.astype(np.float32), False
    image_area = float(width * height)
    has_large_foreground = any((x2 - x1) * (y2 - y1) >= 0.35 * image_area for x1, y1, x2, y2 in foreground_boxes)
    if not has_large_foreground:
        return lines.astype(np.float32), display_lines.astype(np.float32), False
    evidence = (
        np.asarray(display_lines, dtype=np.float32).reshape(-1, 4)
        if display_lines.size
        else np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    )
    if evidence.shape[0] < 4:
        return lines.astype(np.float32), display_lines.astype(np.float32), False
    diag = float(np.hypot(width, height))
    dx = evidence[:, 2] - evidence[:, 0]
    dy = evidence[:, 3] - evidence[:, 1]
    lengths = np.linalg.norm(evidence[:, :2] - evidence[:, 2:], axis=1)
    angles = np.abs(np.degrees(np.arctan2(dy, dx))) % 180.0
    horizontal_distance = np.minimum(angles, np.abs(angles - 180.0))
    shallow = horizontal_distance <= 25.0
    vertical = np.abs(angles - 90.0) <= 8.0
    long_shallow_count = int(np.count_nonzero(shallow & (lengths >= 0.07 * diag)))
    if float(np.mean(shallow)) >= 0.75 and long_shallow_count >= 3 and int(np.count_nonzero(vertical)) <= 1:
        return lines.astype(np.float32), display_lines.astype(np.float32), False
    long_threshold = max(155.0, 0.145 * diag)
    if float(np.max(lengths)) >= long_threshold:
        return lines.astype(np.float32), display_lines.astype(np.float32), False
    empty = np.zeros((0, 4), dtype=np.float32)
    return empty, empty, True


def select_display_lines(
    scored_lines: np.ndarray,
    gray: np.ndarray,
    foreground_boxes: list[tuple[float, float, float, float]],
    foreground_mask: np.ndarray | None = None,
    max_lines: int = 14,
) -> np.ndarray:
    if scored_lines.size == 0:
        return np.zeros((0, 4), dtype=np.float32)

    height, width = gray.shape
    diag = float(np.hypot(width, height))
    lines = np.asarray(scored_lines, dtype=np.float32).reshape(-1, 5)
    selected: list[tuple[float, np.ndarray]] = []
    fallback: list[tuple[float, np.ndarray]] = []

    for row in lines:
        line = row[:4]
        score = float(row[4])
        x1, y1, x2, y2 = [float(v) for v in line]
        dx = x2 - x1
        dy = y2 - y1
        length = float(np.hypot(dx, dy))
        if length < max(46.0, 0.045 * diag):
            continue
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        angle = abs(float(np.degrees(np.arctan2(dy, dx)))) % 180.0
        near_vertical = abs(angle - 90.0) <= 8.0
        border_line = (
            (max(x1, x2) <= 0.018 * width)
            or (min(x1, x2) >= 0.982 * width)
            or (max(y1, y2) <= 0.018 * height)
            or (min(y1, y2) >= 0.982 * height)
        )
        if border_line:
            continue
        top_structure = cy <= 0.31 * height or max(y1, y2) <= 0.39 * height
        side_structure = ((cx <= 0.18 * width) or (cx >= 0.80 * width)) and (
            cy <= 0.72 * height or (near_vertical and cy <= 0.76 * height)
        )
        if near_vertical and cy >= 0.62 * height and (cx <= 0.055 * width or cx >= 0.945 * width):
            continue
        crop_side_fragment = (min(x1, x2) <= 0.012 * width or max(x1, x2) >= 0.988 * width) and not near_vertical
        if side_structure and not top_structure and crop_side_fragment:
            continue
        mask_fraction = sample_mask_fraction(line, foreground_mask)
        foreground_fraction = effective_foreground_fraction(line, foreground_boxes, foreground_mask)
        can_use_mask_visibility = foreground_mask is not None
        if can_use_mask_visibility and mask_fraction <= 0.10:
            visible_segments = [line.astype(np.float32)]
        else:
            visible_segments = split_line_outside_foreground(line, foreground_boxes, min_length=max(46.0, 0.045 * diag))
        if foreground_fraction > 0.05 and not visible_segments:
            continue
        if top_structure or side_structure:
            for visible_line in visible_segments:
                visible_length = float(np.hypot(visible_line[2] - visible_line[0], visible_line[3] - visible_line[1]))
                selected.append((score * min(1.0, visible_length / max(length, 1e-6)) + 0.25 * visible_length, visible_line))
        elif cy <= 0.48 * height and length >= 0.075 * diag:
            for visible_line in visible_segments:
                visible_length = float(np.hypot(visible_line[2] - visible_line[0], visible_line[3] - visible_line[1]))
                fallback.append((score * min(1.0, visible_length / max(length, 1e-6)), visible_line))

    target_min_lines = min(6, max_lines)
    if len(selected) < target_min_lines:
        selected.extend(sorted(fallback, key=lambda item: item[0], reverse=True)[: target_min_lines - len(selected)])
    if not selected:
        order = np.argsort(-lines[:, 4])[: min(max_lines, lines.shape[0])]
        return lines[order, :4].astype(np.float32)

    selected = suppress_near_duplicate_lines(selected, width, height)
    selected = suppress_dense_parallel_texture_bands(selected, width, height)
    selected = sorted(selected, key=lambda item: item[0], reverse=True)[:max_lines]
    return np.asarray([line for _score, line in selected], dtype=np.float32)


def select_light_shadow_lines(
    candidate_lines: np.ndarray,
    image_bgr: np.ndarray,
    gray: np.ndarray,
    foreground_boxes: list[tuple[float, float, float, float]],
    room_lines: np.ndarray,
    strict_occlusion_boxes: list[tuple[float, float, float, float]] | None = None,
    foreground_mask: np.ndarray | None = None,
    max_lines: int = 8,
) -> np.ndarray:
    if candidate_lines.size == 0:
        return np.zeros((0, 4), dtype=np.float32)

    height, width = gray.shape
    diag = float(np.hypot(width, height))
    strict_occlusion_boxes = strict_occlusion_boxes or []
    has_large_foreground = any((x2 - x1) * (y2 - y1) >= 0.22 * width * height for x1, y1, x2, y2 in foreground_boxes)
    has_person_like_foreground = any(
        (x2 - x1) * (y2 - y1) >= 0.18 * width * height and y1 <= 0.30 * height
        for x1, y1, x2, y2 in foreground_boxes
    )
    scored: list[tuple[float, np.ndarray]] = []
    for line in np.asarray(candidate_lines, dtype=np.float32).reshape(-1, 4):
        x1, y1, x2, y2 = [float(v) for v in line]
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < max(70.0, 0.065 * diag):
            continue
        if is_blue_cyan_annotation_line(image_bgr, line, min_hit_fraction=0.18):
            continue
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        angle = abs(float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))) % 180.0
        axis_distance = min(angle, abs(angle - 90.0), abs(angle - 180.0))
        near_horizontal = min(angle, abs(angle - 180.0)) <= 8.0
        side_edge = (cx <= 0.20 * width) or (cx >= 0.80 * width)
        border_line = (
            (max(x1, x2) <= 0.018 * width)
            or (min(x1, x2) >= 0.982 * width)
            or (max(y1, y2) <= 0.018 * height)
            or (min(y1, y2) >= 0.982 * height)
        )
        if border_line:
            continue
        if min(y1, y2) <= 0.06 * height and cy <= 0.18 * height:
            continue
        foreground_fraction = effective_foreground_fraction(line, foreground_boxes, foreground_mask)
        strict_occlusion_fraction = sample_foreground_fraction(line, strict_occlusion_boxes)
        if strict_occlusion_fraction >= 0.42:
            continue
        if strict_occlusion_boxes and line_near_box_border(line, strict_occlusion_boxes, tolerance=max(8.0, 0.012 * diag)):
            continue
        foreground_limit = 0.04 if has_person_like_foreground else 1.01
        upper_background_light_candidate = (
            has_person_like_foreground
            and cy <= 0.24 * height
            and foreground_fraction <= 0.16
            and side_edge
        )
        if foreground_fraction > foreground_limit and not upper_background_light_candidate:
            continue
        if has_large_foreground and cy <= 0.35 * height and 0.20 * width <= cx <= 0.80 * width and not side_edge:
            continue
        if has_large_foreground and side_edge and cy > 0.20 * height and min(y1, y2) > 0.14 * height and axis_distance > 8.0:
            continue
        if has_large_foreground and has_person_like_foreground and cy > 0.48 * height:
            continue
        shadow_score = line_shadow_boundary_score(gray, line)
        if shadow_score < 18.0:
            continue
        luminance_delta, chroma_delta = line_luminance_chroma_delta(image_bgr, line)
        if luminance_delta < 45.0:
            continue
        if chroma_delta > max(16.0, luminance_delta * 0.70):
            continue
        _contrast, contrast_support = line_normal_contrast_stats(gray, line)
        if contrast_support < 0.42:
            continue
        strong_illumination_boundary = (
            shadow_score >= 76.0
            and luminance_delta >= 58.0
            and contrast_support >= 0.55
            and cy <= 0.46 * height
        )
        axis_light_boundary = (
            axis_distance <= 8.0
            and side_edge
            and length >= 0.12 * diag
            and luminance_delta >= 85.0
            and chroma_delta <= max(22.0, luminance_delta * 0.28)
            and contrast_support >= 0.72
        )
        if axis_distance <= 8.0 and cy < 0.58 * height and not (
            axis_light_boundary
            or strong_illumination_boundary
            or (near_horizontal and room_lines.shape[0] < 3 and length >= 0.12 * diag)
        ):
            continue
        if room_lines.shape[0] >= 3 and line_near_existing(line, room_lines, width, height):
            if axis_distance <= 8.0 or not strong_illumination_boundary:
                continue
        # Prefer real illumination boundaries: long, high-contrast lines in the
        # visible room/background, not many short texture strokes.
        background_bonus = 1.0
        if cy <= 0.48 * height:
            background_bonus += 0.35
        if side_edge:
            background_bonus += 0.20
        scored.append((length * (1.0 + min(1.0, shadow_score / 60.0)) * background_bonus, line))

    if not scored:
        return np.zeros((0, 4), dtype=np.float32)
    selected = suppress_near_duplicate_lines(scored, width, height)
    selected = sorted(selected, key=lambda item: item[0], reverse=True)[:max_lines]
    return np.asarray([line for _score, line in selected], dtype=np.float32)


def line_near_existing(line: np.ndarray, existing: np.ndarray, width: int, height: int) -> bool:
    if existing.size == 0:
        return False
    diag = float(np.hypot(width, height))
    direction = line_direction(line)
    normal = np.array([-direction[1], direction[0]], dtype=np.float32)
    point = line[:2].astype(np.float32)
    for other in np.asarray(existing, dtype=np.float32).reshape(-1, 4):
        other_direction = line_direction(other)
        angle_delta = abs(float(direction[0] * other_direction[1] - direction[1] * other_direction[0]))
        if angle_delta > np.sin(np.deg2rad(5.0)):
            continue
        distance = abs(float((other[:2].astype(np.float32) - point) @ normal))
        if distance <= max(10.0, 0.010 * diag):
            return True
    return False


def remove_lines_near_light_boundaries(
    room_display_lines: np.ndarray,
    light_shadow_lines: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    if room_display_lines.size == 0 or light_shadow_lines.size == 0:
        return room_display_lines.astype(np.float32)
    kept: list[np.ndarray] = []
    for line in np.asarray(room_display_lines, dtype=np.float32).reshape(-1, 4):
        if line_near_existing(line, light_shadow_lines, width, height):
            continue
        kept.append(line)
    if not kept:
        return np.zeros((0, 4), dtype=np.float32)
    return np.asarray(kept, dtype=np.float32)


def visible_line_length_outside_foreground(line: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> float:
    return float(
        sum(
            np.hypot(segment[2] - segment[0], segment[3] - segment[1])
            for segment in split_line_outside_foreground(line, boxes, min_length=1.0)
        )
    )


def split_line_outside_foreground(
    line: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    min_length: float,
) -> list[np.ndarray]:
    if not boxes:
        return [np.asarray(line, dtype=np.float32)]
    x1, y1, x2, y2 = [float(v) for v in line]
    dx = x2 - x1
    dy = y2 - y1
    full_length = float(np.hypot(dx, dy))
    if full_length < 1e-6:
        return []
    covered: list[tuple[float, float]] = []
    for box in boxes:
        interval = line_box_interval((x1, y1, x2, y2), box)
        if interval is not None:
            covered.append(interval)
    if not covered:
        return [np.asarray(line, dtype=np.float32)] if full_length >= min_length else []
    covered = merge_intervals(covered)
    visible = subtract_intervals([(0.0, 1.0)], covered)
    segments: list[np.ndarray] = []
    for start, end in visible:
        if end - start <= 1e-4:
            continue
        segment_length = full_length * (end - start)
        if segment_length < min_length:
            continue
        sx = x1 + dx * start
        sy = y1 + dy * start
        ex = x1 + dx * end
        ey = y1 + dy * end
        segments.append(np.asarray([sx, sy, ex, ey], dtype=np.float32))
    return segments


def extend_background_line_segment(
    line: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    width: int,
    height: int,
    max_extension: float,
    margin: float = 5.0,
) -> np.ndarray:
    """Extend a visible background segment until it reaches an occluder.

    This is used for soft ceiling/wall boundaries that are visible on one side
    of a foreground object. The extension stops before foreground boxes, so the
    review overlay can show the room plane without drawing through hair/faces.
    """
    x1, y1, x2, y2 = [float(v) for v in line]
    dx = x2 - x1
    dy = y2 - y1
    length = float(np.hypot(dx, dy))
    if length < 1e-6 or max_extension <= 1.0:
        return np.asarray(line, dtype=np.float32)
    direction = np.asarray([dx / length, dy / length], dtype=np.float32)
    start = extend_line_endpoint_until_blocked(
        np.asarray([x1, y1], dtype=np.float32),
        -direction,
        boxes,
        width,
        height,
        max_extension=max_extension,
        margin=margin,
    )
    end = extend_line_endpoint_until_blocked(
        np.asarray([x2, y2], dtype=np.float32),
        direction,
        boxes,
        width,
        height,
        max_extension=max_extension,
        margin=margin,
    )
    return np.asarray([start[0], start[1], end[0], end[1]], dtype=np.float32)


def extend_line_endpoint_until_blocked(
    point: np.ndarray,
    direction: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    width: int,
    height: int,
    max_extension: float,
    margin: float,
) -> np.ndarray:
    step = 2.0
    max_steps = int(max(1.0, max_extension / step))
    last = point.astype(np.float32)
    for idx in range(1, max_steps + 1):
        candidate = point + direction * float(idx * step)
        x = float(candidate[0])
        y = float(candidate[1])
        if x < 0.0 or x > float(width - 1) or y < 0.0 or y > float(height - 1):
            break
        if point_inside_any_box(x, y, boxes, margin=margin):
            break
        last = candidate.astype(np.float32)
    return last


def point_inside_any_box(
    x: float,
    y: float,
    boxes: list[tuple[float, float, float, float]],
    margin: float,
) -> bool:
    return any(
        (bx1 - margin) <= x <= (bx2 + margin) and (by1 - margin) <= y <= (by2 + margin)
        for bx1, by1, bx2, by2 in boxes
    )


def line_box_interval(
    line: tuple[float, float, float, float],
    box: tuple[float, float, float, float],
) -> tuple[float, float] | None:
    x1, y1, x2, y2 = line
    bx1, by1, bx2, by2 = box
    dx = x2 - x1
    dy = y2 - y1
    t0 = 0.0
    t1 = 1.0
    for p, q in ((-dx, x1 - bx1), (dx, bx2 - x1), (-dy, y1 - by1), (dy, by2 - y1)):
        if abs(p) < 1e-9:
            if q < 0:
                return None
            continue
        r = q / p
        if p < 0:
            if r > t1:
                return None
            t0 = max(t0, r)
        else:
            if r < t0:
                return None
            t1 = min(t1, r)
    if t1 <= t0:
        return None
    return max(0.0, t0), min(1.0, t1)


def line_near_box_border(
    line: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    tolerance: float,
) -> bool:
    if not boxes:
        return False
    x1, y1, x2, y2 = [float(v) for v in line]
    dx = x2 - x1
    dy = y2 - y1
    angle = abs(float(np.degrees(np.arctan2(dy, dx)))) % 180.0
    near_horizontal = min(angle, abs(angle - 180.0)) <= 5.0
    near_vertical = abs(angle - 90.0) <= 5.0
    lx1, lx2 = min(x1, x2), max(x1, x2)
    ly1, ly2 = min(y1, y2), max(y1, y2)
    for bx1, by1, bx2, by2 in boxes:
        if near_horizontal:
            overlaps_x = min(lx2, bx2) - max(lx1, bx1) >= tolerance
            if overlaps_x and (abs(y1 - by1) <= tolerance or abs(y1 - by2) <= tolerance):
                return True
        if near_vertical:
            overlaps_y = min(ly2, by2) - max(ly1, by1) >= tolerance
            if overlaps_y and (abs(x1 - bx1) <= tolerance or abs(x1 - bx2) <= tolerance):
                return True
    return False


def line_touches_foreground_border(
    line: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    tolerance: float,
) -> bool:
    if not boxes:
        return False
    x1, y1, x2, y2 = [float(v) for v in line]
    for t in np.linspace(0.0, 1.0, 9):
        x = x1 + (x2 - x1) * float(t)
        y = y1 + (y2 - y1) * float(t)
        for bx1, by1, bx2, by2 in boxes:
            within_x = bx1 - tolerance <= x <= bx2 + tolerance
            within_y = by1 - tolerance <= y <= by2 + tolerance
            near_vertical_border = (abs(x - bx1) <= tolerance or abs(x - bx2) <= tolerance) and within_y
            near_horizontal_border = (abs(y - by1) <= tolerance or abs(y - by2) <= tolerance) and within_x
            if near_vertical_border or near_horizontal_border:
                return True
    return False


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        start = max(0.0, start)
        end = min(1.0, end)
        if end <= start:
            continue
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def subtract_intervals(
    bases: list[tuple[float, float]],
    covered: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    visible = bases
    for c_start, c_end in covered:
        next_visible: list[tuple[float, float]] = []
        for start, end in visible:
            if c_end <= start or c_start >= end:
                next_visible.append((start, end))
                continue
            if c_start > start:
                next_visible.append((start, min(c_start, end)))
            if c_end < end:
                next_visible.append((max(c_end, start), end))
        visible = next_visible
        if not visible:
            break
    return visible


def line_shadow_boundary_score(gray: np.ndarray, line: np.ndarray) -> float:
    height, width = gray.shape
    x1, y1, x2, y2 = [float(v) for v in line]
    dx = x2 - x1
    dy = y2 - y1
    norm = float(np.hypot(dx, dy))
    if norm < 1e-6:
        return 0.0
    nx = -dy / norm
    ny = dx / norm
    left_values: list[float] = []
    right_values: list[float] = []
    for t in np.linspace(0.18, 0.82, 7):
        x = x1 + dx * float(t)
        y = y1 + dy * float(t)
        left: list[int] = []
        right: list[int] = []
        for offset in range(10, 30, 4):
            ax = int(round(x + nx * offset))
            ay = int(round(y + ny * offset))
            bx = int(round(x - nx * offset))
            by = int(round(y - ny * offset))
            if 0 <= ax < width and 0 <= ay < height:
                left.append(int(gray[ay, ax]))
            if 0 <= bx < width and 0 <= by < height:
                right.append(int(gray[by, bx]))
        if left and right:
            left_values.append(float(np.mean(left)))
            right_values.append(float(np.mean(right)))
    if not left_values or not right_values:
        return 0.0
    left_mean = float(np.mean(left_values))
    right_mean = float(np.mean(right_values))
    side_delta = abs(left_mean - right_mean)
    darker = min(left_mean, right_mean)
    darker_bonus = max(0.0, (150.0 - darker) / 3.0)
    return side_delta + min(28.0, darker_bonus)


def line_luminance_chroma_delta(image_bgr: np.ndarray, line: np.ndarray) -> tuple[float, float]:
    height, width = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    x1, y1, x2, y2 = [float(v) for v in line]
    dx = x2 - x1
    dy = y2 - y1
    norm = float(np.hypot(dx, dy))
    if norm < 1e-6:
        return 0.0, 0.0
    nx = -dy / norm
    ny = dx / norm
    left_hsv: list[np.ndarray] = []
    right_hsv: list[np.ndarray] = []
    for t in np.linspace(0.18, 0.82, 7):
        x = x1 + dx * float(t)
        y = y1 + dy * float(t)
        for offset in range(10, 28, 5):
            ax = int(round(x + nx * offset))
            ay = int(round(y + ny * offset))
            bx = int(round(x - nx * offset))
            by = int(round(y - ny * offset))
            if 0 <= ax < width and 0 <= ay < height:
                left_hsv.append(hsv[ay, ax].astype(np.float32))
            if 0 <= bx < width and 0 <= by < height:
                right_hsv.append(hsv[by, bx].astype(np.float32))
    if not left_hsv or not right_hsv:
        return 0.0, 0.0
    left = np.asarray(left_hsv, dtype=np.float32)
    right = np.asarray(right_hsv, dtype=np.float32)
    luminance_delta = abs(float(left[:, 2].mean() - right[:, 2].mean()))
    saturation_delta = abs(float(left[:, 1].mean() - right[:, 1].mean()))
    hue_delta = abs(float(left[:, 0].mean() - right[:, 0].mean()))
    hue_delta = min(hue_delta, 180.0 - hue_delta) * 0.25
    return luminance_delta, saturation_delta + hue_delta


def is_blue_cyan_annotation_line(image_bgr: np.ndarray, line: np.ndarray, min_hit_fraction: float = 0.48) -> bool:
    """Detect pre-drawn blue/cyan guide marks overlaid on screenshots."""
    height, width = image_bgr.shape[:2]
    cache = getattr(is_blue_cyan_annotation_line, "_hsv_cache", None)
    if isinstance(cache, dict) and cache.get("image") is image_bgr:
        hsv = cache["hsv"]
    else:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        setattr(is_blue_cyan_annotation_line, "_hsv_cache", {"image": image_bgr, "hsv": hsv})
    x1, y1, x2, y2 = [float(v) for v in line]
    dx = x2 - x1
    dy = y2 - y1
    norm = float(np.hypot(dx, dy))
    if norm < 1e-6:
        return False
    nx = -dy / norm
    ny = dx / norm
    blue_hits = 0
    valid_samples = 0
    nearby_blue_hits = 0
    dominant_hues: list[float] = []
    dominant_saturations: list[float] = []
    nearby_hues: list[float] = []
    nearby_saturations: list[float] = []
    nearby_blue_fractions: list[float] = []
    for t in np.linspace(0.06, 0.94, 17):
        center_x = x1 + dx * float(t)
        center_y = y1 + dy * float(t)
        local: list[np.ndarray] = []
        for offset in (-5.0, -3.0, -1.0, 0.0, 1.0, 3.0, 5.0):
            x = int(round(center_x + nx * offset))
            y = int(round(center_y + ny * offset))
            if 0 <= x < width and 0 <= y < height:
                local.append(hsv[y, x].astype(np.float32))
        if not local:
            continue
        valid_samples += 1
        values = np.asarray(local, dtype=np.float32)
        hue = values[:, 0]
        saturation = values[:, 1]
        value = values[:, 2]
        blue_cyan = ((hue >= 78.0) & (hue <= 132.0) & (saturation >= 70.0) & (value >= 45.0))
        if blue_cyan.any():
            blue_hits += 1
            dominant = values[blue_cyan]
            dominant_hues.extend(dominant[:, 0].tolist())
            dominant_saturations.extend(dominant[:, 1].tolist())

        px = int(round(center_x))
        py = int(round(center_y))
        radius = 5
        patch = hsv[max(0, py - radius) : min(height, py + radius + 1), max(0, px - radius) : min(width, px + radius + 1)]
        if patch.size:
            patch_values = patch.reshape(-1, 3).astype(np.float32)
            patch_hue = patch_values[:, 0]
            patch_saturation = patch_values[:, 1]
            patch_value = patch_values[:, 2]
            nearby_blue = ((patch_hue >= 78.0) & (patch_hue <= 135.0) & (patch_saturation >= 58.0) & (patch_value >= 45.0))
            if nearby_blue.any():
                nearby_blue_hits += 1
                nearby = patch_values[nearby_blue]
                nearby_hues.extend(nearby[:, 0].tolist())
                nearby_saturations.extend(nearby[:, 1].tolist())
                nearby_blue_fractions.append(float(nearby_blue.mean()))

    if valid_samples < 5:
        return False
    direct_fraction = blue_hits / valid_samples
    nearby_fraction = nearby_blue_hits / valid_samples
    if len(dominant_hues) >= 4 and direct_fraction >= min_hit_fraction:
        return float(np.std(np.asarray(dominant_hues, dtype=np.float32))) <= 22.0 and float(
            np.mean(np.asarray(dominant_saturations, dtype=np.float32))
        ) >= 95.0
    if len(nearby_hues) < 6 or nearby_fraction < min(min_hit_fraction, 0.18):
        return False
    hue_std = float(np.std(np.asarray(nearby_hues, dtype=np.float32)))
    saturation_mean = float(np.mean(np.asarray(nearby_saturations, dtype=np.float32)))
    median_blue_fraction = float(np.median(np.asarray(nearby_blue_fractions, dtype=np.float32)))
    return hue_std <= 24.0 and saturation_mean >= 82.0 and median_blue_fraction <= 0.36


def suppress_near_duplicate_lines(
    scored_lines: list[tuple[float, np.ndarray]],
    width: int,
    height: int,
) -> list[tuple[float, np.ndarray]]:
    kept: list[tuple[float, np.ndarray]] = []
    diag = float(np.hypot(width, height))
    for score, line in sorted(scored_lines, key=lambda item: item[0], reverse=True):
        direction = line_direction(line)
        p = line[:2].astype(np.float32)
        normal = np.array([-direction[1], direction[0]], dtype=np.float32)
        duplicate = False
        for _kept_score, kept_line in kept:
            kept_direction = line_direction(kept_line)
            angle_delta = abs(float(direction[0] * kept_direction[1] - direction[1] * kept_direction[0]))
            if angle_delta > np.sin(np.deg2rad(4.0)):
                continue
            kp = kept_line[:2].astype(np.float32)
            distance = abs(float((kp - p) @ normal))
            if distance <= max(8.0, 0.008 * diag):
                duplicate = True
                break
        if not duplicate:
            kept.append((score, line))
    return kept


def suppress_dense_parallel_texture_bands(
    scored_lines: list[tuple[float, np.ndarray]],
    width: int,
    height: int,
) -> list[tuple[float, np.ndarray]]:
    if len(scored_lines) < 4:
        return scored_lines

    vertical_items: list[tuple[int, float, float, float]] = []
    for idx, (_score, line) in enumerate(scored_lines):
        x1, y1, x2, y2 = [float(v) for v in line]
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < 0.22 * height:
            continue
        angle = abs(float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))) % 180.0
        if abs(angle - 90.0) > 7.0:
            continue
        cx = 0.5 * (x1 + x2)
        y_span = abs(y2 - y1)
        vertical_items.append((idx, cx, length, y_span))
    if len(vertical_items) < 4:
        return scored_lines

    remove: set[int] = set()
    max_gap = max(26.0, 0.040 * width)
    items = sorted(vertical_items, key=lambda item: item[1])
    group: list[tuple[int, float, float, float]] = []

    def flush_group(group_items: list[tuple[int, float, float, float]]) -> None:
        if len(group_items) < 4:
            return
        x_span = group_items[-1][1] - group_items[0][1]
        mean_y_span = float(np.mean([item[3] for item in group_items]))
        if x_span < 0.060 * width or mean_y_span < 0.22 * height:
            return
        for idx, _cx, _length, _y_span in group_items:
            remove.add(idx)

    for item in items:
        if not group:
            group = [item]
            continue
        if item[1] - group[-1][1] <= max_gap:
            group.append(item)
        else:
            flush_group(group)
            group = [item]
    flush_group(group)

    if not remove:
        compacted = scored_lines
    else:
        compacted = [item for idx, item in enumerate(scored_lines) if idx not in remove]
    return suppress_dense_horizontal_bands(compacted, width, height)


def suppress_dense_horizontal_bands(
    scored_lines: list[tuple[float, np.ndarray]],
    width: int,
    height: int,
) -> list[tuple[float, np.ndarray]]:
    if len(scored_lines) < 5:
        return scored_lines

    horizontal_items: list[tuple[int, float, float]] = []
    for idx, (_score, line) in enumerate(scored_lines):
        x1, y1, x2, y2 = [float(v) for v in line]
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < 0.30 * width:
            continue
        angle = abs(float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))) % 180.0
        if min(angle, abs(angle - 180.0)) > 5.0:
            continue
        cy = 0.5 * (y1 + y2)
        if cy > 0.50 * height:
            continue
        horizontal_items.append((idx, cy, length))
    if len(horizontal_items) < 5:
        return scored_lines

    remove: set[int] = set()
    max_gap = max(28.0, 0.045 * height)
    items = sorted(horizontal_items, key=lambda item: item[1])
    group: list[tuple[int, float, float]] = []

    def flush_group(group_items: list[tuple[int, float, float]]) -> None:
        if len(group_items) < 5:
            return
        y_span = group_items[-1][1] - group_items[0][1]
        if y_span > 0.25 * height:
            return
        keep = {
            idx
            for idx, _cy, _length in sorted(
                group_items,
                key=lambda item: (float(scored_lines[item[0]][0]), item[2]),
                reverse=True,
            )[:3]
        }
        for idx, _cy, _length in group_items:
            if idx not in keep:
                remove.add(idx)

    for item in items:
        if not group:
            group = [item]
            continue
        if item[1] - group[-1][1] <= max_gap:
            group.append(item)
        else:
            flush_group(group)
            group = [item]
    flush_group(group)

    if not remove:
        return scored_lines
    return [item for idx, item in enumerate(scored_lines) if idx not in remove]


def sample_foreground_fraction(line: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> float:
    if not boxes:
        return 0.0
    x1, y1, x2, y2 = [float(v) for v in line]
    samples = 0
    inside = 0
    for t in np.linspace(0.1, 0.9, 9):
        x = x1 + (x2 - x1) * float(t)
        y = y1 + (y2 - y1) * float(t)
        samples += 1
        if any(x >= bx1 and x <= bx2 and y >= by1 and y <= by2 for bx1, by1, bx2, by2 in boxes):
            inside += 1
    return inside / samples if samples else 0.0


def sample_mask_fraction(line: np.ndarray, mask: np.ndarray | None, samples_count: int = 17) -> float:
    if mask is None:
        return 1.0
    height, width = mask.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in line]
    samples = 0
    inside = 0
    for t in np.linspace(0.08, 0.92, samples_count):
        x = int(round(x1 + (x2 - x1) * float(t)))
        y = int(round(y1 + (y2 - y1) * float(t)))
        if 0 <= x < width and 0 <= y < height:
            samples += 1
            if mask[y, x] > 0:
                inside += 1
    return inside / samples if samples else 1.0


def effective_foreground_fraction(
    line: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    mask: np.ndarray | None,
) -> float:
    box_fraction = sample_foreground_fraction(line, boxes)
    if mask is None:
        return box_fraction
    mask_fraction = sample_mask_fraction(line, mask)
    if box_fraction > 0.0:
        return min(box_fraction, mask_fraction)
    if mask_fraction >= 0.55:
        return mask_fraction
    return 0.0


def line_normal_contrast(gray: np.ndarray, line: np.ndarray) -> float:
    mean, _support = line_normal_contrast_stats(gray, line)
    return mean


def line_normal_contrast_stats(gray: np.ndarray, line: np.ndarray) -> tuple[float, float]:
    height, width = gray.shape
    x1, y1, x2, y2 = [float(v) for v in line]
    dx = x2 - x1
    dy = y2 - y1
    norm = float(np.hypot(dx, dy))
    if norm < 1e-6:
        return 0.0, 0.0
    nx = -dy / norm
    ny = dx / norm
    values: list[float] = []
    for t in np.linspace(0.12, 0.88, 9):
        x = x1 + dx * float(t)
        y = y1 + dy * float(t)
        left: list[int] = []
        right: list[int] = []
        for offset in range(2, 8):
            ax = int(round(x + nx * offset))
            ay = int(round(y + ny * offset))
            bx = int(round(x - nx * offset))
            by = int(round(y - ny * offset))
            if 0 <= ax < width and 0 <= ay < height and 0 <= bx < width and 0 <= by < height:
                left.append(int(gray[ay, ax]))
                right.append(int(gray[by, bx]))
        if left and right:
            values.append(abs(float(np.mean(left)) - float(np.mean(right))))
    if not values:
        return 0.0, 0.0
    mean = float(np.mean(values))
    support_threshold = max(5.0, min(18.0, 0.45 * mean))
    support = float(np.mean(np.asarray(values, dtype=np.float32) >= support_threshold))
    return mean, support


def merge_collinear_lines(lines: np.ndarray, width: int, height: int) -> np.ndarray:
    lines = np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    if lines.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    lengths = np.linalg.norm(lines[:, :2] - lines[:, 2:], axis=1)
    order = np.argsort(-lengths)
    clusters: list[list[np.ndarray]] = []
    diag = float(np.hypot(width, height))
    max_perp = max(9.0, 0.010 * diag)
    max_gap = max(30.0, 0.030 * diag)
    for idx in order:
        line = lines[idx]
        placed = False
        for cluster in clusters:
            if can_merge(line, cluster, max_perp=max_perp, max_gap=max_gap):
                cluster.append(line)
                placed = True
                break
        if not placed:
            clusters.append([line])

    merged: list[np.ndarray] = []
    for cluster in clusters:
        merged.append(fit_cluster_line(cluster))
    return np.asarray(merged, dtype=np.float32)


def can_merge(line: np.ndarray, cluster: list[np.ndarray], max_perp: float, max_gap: float) -> bool:
    cluster_line = fit_cluster_line(cluster)
    direction = line_direction(cluster_line)
    direction2 = line_direction(line)
    if abs(float(direction[0] * direction2[1] - direction[1] * direction2[0])) > np.sin(np.deg2rad(5.0)):
        return False
    points = np.asarray(cluster, dtype=np.float32).reshape(-1, 2)
    line_points = np.asarray(line, dtype=np.float32).reshape(2, 2)
    origin = points.mean(axis=0)
    normal = np.array([-direction[1], direction[0]], dtype=np.float32)
    if float(np.max(np.abs((line_points - origin) @ normal))) > max_perp:
        return False
    cluster_proj = (points - origin) @ direction
    line_proj = (line_points - origin) @ direction
    gap = max(float(line_proj.min() - cluster_proj.max()), float(cluster_proj.min() - line_proj.max()), 0.0)
    return gap <= max_gap


def fit_cluster_line(cluster: list[np.ndarray]) -> np.ndarray:
    points = np.asarray(cluster, dtype=np.float32).reshape(-1, 2)
    center = points.mean(axis=0)
    if len(points) < 2:
        return np.asarray(cluster[0], dtype=np.float32)
    _u, _s, vt = np.linalg.svd(points - center, full_matrices=False)
    direction = vt[0].astype(np.float32)
    projections = (points - center) @ direction
    p1 = center + direction * projections.min()
    p2 = center + direction * projections.max()
    return np.array([p1[0], p1[1], p2[0], p2[1]], dtype=np.float32)


def line_direction(line: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = [float(v) for v in line]
    direction = np.array([x2 - x1, y2 - y1], dtype=np.float32)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        return np.array([1.0, 0.0], dtype=np.float32)
    direction = direction / norm
    if direction[0] < 0:
        direction = -direction
    return direction
