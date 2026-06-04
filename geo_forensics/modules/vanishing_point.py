from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from geo_forensics.features.meaningful_lines import (
    extract_room_structure_lines,
    is_blue_cyan_annotation_line,
    line_luminance_chroma_delta,
    line_near_existing,
    line_normal_contrast_stats,
    line_shadow_boundary_score,
    line_touches_foreground_border,
    sample_foreground_fraction,
)
from geo_forensics.io import relpath
from geo_forensics.labels import compute_confidence, threshold_label
from geo_forensics.types import ModuleResult, unavailable_result
from geo_forensics.visualization.physical_geometry_overlay import save_physical_geometry_overlay
from geo_forensics.visualization.vanishing_point_overlay import save_vanishing_point_overlay


@dataclass
class VanishingPointAnalysis:
    image_size: tuple[int, int]
    lines: np.ndarray
    display_lines: np.ndarray
    display_inlier_mask: np.ndarray
    light_shadow_lines: np.ndarray
    foreground_boxes: np.ndarray
    inlier_mask: np.ndarray
    vanishing_point: tuple[float, float]
    inlier_ratio: float
    weighted_inlier_ratio: float
    median_line_error_fraction: float
    intersections_used: int
    fake_probability: float
    extraction_meta: dict[str, Any]


@dataclass
class PhysicalGeometryEvidence:
    has_structural_geometry: bool
    pre_annotated: bool
    natural_texture: bool
    diagram_scene: bool
    suppress_lines: bool
    context_room_lines: np.ndarray
    context_feature_summary: dict[str, Any]
    room_lines: np.ndarray
    room_inlier_mask: np.ndarray
    light_shadow_lines: np.ndarray


def predict_vanishing_point(
    image_path: Path,
    output_dir: Path | None = None,
    save_debug_overlays: bool = False,
) -> ModuleResult:
    overlay_paths: list[str] = []
    try:
        analysis = analyze_vanishing_point(image_path)
    except Exception as exc:
        return unavailable_result(
            "no_vanishing_point",
            notes=[str(exc)],
            feature_extractor="opencv_lsd_vanishing_point",
        )

    feature_summary: dict[str, Any] = analysis_feature_summary(analysis)
    evidence = select_physical_geometry_evidence(analysis, image_path=image_path)
    feature_summary.update(evidence.context_feature_summary)
    if output_dir is not None:
        if save_debug_overlays:
            overlay_path = output_dir / "overlays" / "vanishing_point.png"
            save_vanishing_point_overlay(
                image_path=image_path,
                lines=evidence.room_lines,
                inlier_mask=evidence.room_inlier_mask,
                vanishing_point=analysis.vanishing_point,
                output_path=overlay_path,
                metrics={
                    "inlier_ratio": analysis.inlier_ratio,
                    "weighted_inlier_ratio": analysis.weighted_inlier_ratio,
                    "median_line_error_fraction": analysis.median_line_error_fraction,
                    "fake_probability": analysis.fake_probability,
                },
            )
            overlay_paths.append(relpath(overlay_path) or str(overlay_path))
        physical_overlay_path = output_dir / "overlays" / "physical_geometry.png"
        save_physical_geometry_overlay(
            image_path=image_path,
            room_lines=evidence.room_lines,
            room_inlier_mask=evidence.room_inlier_mask,
            light_shadow_lines=evidence.light_shadow_lines,
            output_path=physical_overlay_path,
            metrics={
                "weighted_inlier_ratio": analysis.weighted_inlier_ratio,
                "fake_probability": analysis.fake_probability,
                "context_only": not evidence.has_structural_geometry,
                "pre_annotated": evidence.pre_annotated,
                "natural_texture": evidence.natural_texture,
                "diagram_scene": evidence.diagram_scene,
                **evidence.context_feature_summary,
            },
            foreground_boxes=analysis.foreground_boxes,
            analysis_roi_xyxy=analysis.extraction_meta.get("analysis_roi_xyxy"),
        )
        overlay_paths.append(relpath(physical_overlay_path) or str(physical_overlay_path))

    if evidence.pre_annotated:
        return unavailable_result(
            "pre_annotated_image",
            notes=[
                "Vanishing-point check skipped: the image already contains colored guide/annotation lines, so they cannot be used as independent scene geometry.",
            ],
            feature_extractor="opencv_lsd_vanishing_point",
            feature_summary=feature_summary,
            overlays=overlay_paths,
        )

    if not evidence.has_structural_geometry:
        notes = [
            "Vanishing-point check skipped: the image does not contain enough stable hard-edged architectural/object lines. Soft fabric, hair, bodies, and wrinkles are not valid perspective geometry.",
        ]
        if evidence.natural_texture:
            notes = [
                "Vanishing-point check skipped: long natural horizon/wave/texture bands were detected, but they are not valid room/object geometry and were not used as evidence.",
            ]
        elif evidence.diagram_scene:
            notes = [
                "Vanishing-point check skipped: the image looks like a diagram/slide rather than a physical photo, so chart boxes, arrows, and UI lines were not used as scene geometry.",
            ]
        elif evidence.context_room_lines.shape[0] >= 3:
            notes = [
                f"Vanishing-point check skipped: {evidence.context_room_lines.shape[0]} stable room/object lines were found and shown for review, but that is not enough for a strict single-vanishing-point decision.",
            ]
        return unavailable_result(
            "insufficient_structural_geometry",
            notes=notes,
            feature_extractor="opencv_lsd_vanishing_point",
            feature_summary=feature_summary,
            overlays=overlay_paths,
        )

    return ModuleResult(
        available=True,
        status="ok",
        checkpoint=None,
        score=analysis.fake_probability,
        fake_probability=analysis.fake_probability,
        real_probability=1.0 - analysis.fake_probability,
        label=threshold_label(analysis.fake_probability),
        confidence=compute_confidence(analysis.fake_probability),
        feature_extractor="opencv_lsd_vanishing_point",
        feature_summary=feature_summary,
        overlays=overlay_paths,
        notes=[],
    )


def select_physical_geometry_evidence(
    analysis: VanishingPointAnalysis,
    image_path: Path | None = None,
) -> PhysicalGeometryEvidence:
    pre_annotated = bool(analysis.extraction_meta.get("colored_guide_overlay_removed"))
    natural_texture = bool(analysis.extraction_meta.get("natural_horizontal_texture_scene"))
    diagram_scene = bool(analysis.extraction_meta.get("nonphotographic_diagram_scene"))
    suppress_lines = pre_annotated or natural_texture or diagram_scene
    has_structural_geometry = has_enough_structural_geometry(analysis) and not suppress_lines

    context_room_lines = np.zeros((0, 4), dtype=np.float32)
    context_feature_summary: dict[str, Any] = {}
    suppressed_context_room_lines = 0
    if not has_structural_geometry and not pre_annotated:
        if not suppress_lines:
            context_room_lines = select_context_room_lines_for_review(
                analysis.display_lines,
                analysis.lines,
                analysis.image_size,
                foreground_boxes=analysis.foreground_boxes,
                image_path=image_path,
            )
            if analysis.light_shadow_lines.shape[0] >= 2 and context_room_lines.shape[0] < 3:
                context_room_lines = np.zeros((0, 4), dtype=np.float32)
            if 0 < context_room_lines.shape[0] < 2:
                suppressed_context_room_lines = int(context_room_lines.shape[0])
                context_room_lines = np.zeros((0, 4), dtype=np.float32)
        context_feature_summary["context_room_lines"] = int(context_room_lines.shape[0])
        context_feature_summary["suppressed_context_room_lines"] = suppressed_context_room_lines
        if suppressed_context_room_lines:
            context_feature_summary["context_room_suppression_reason"] = "single_line_not_enough_for_room_geometry"
        context_feature_summary.update(context_vanishing_point_diagnostics(context_room_lines, analysis.image_size))

    if suppress_lines:
        room_lines = np.zeros((0, 4), dtype=np.float32)
        room_inlier_mask = np.zeros(0, dtype=bool)
        light_shadow_lines = np.zeros((0, 4), dtype=np.float32)
    elif has_structural_geometry:
        room_lines, room_inlier_mask = select_structural_room_lines_for_overlay(
            analysis.display_lines,
            analysis.display_inlier_mask,
            analysis.image_size,
        )
        light_shadow_lines = analysis.light_shadow_lines
    else:
        room_lines = context_room_lines
        room_inlier_mask = np.zeros(room_lines.shape[0], dtype=bool)
        light_shadow_lines = analysis.light_shadow_lines

    suppressed_local_room_cluster_lines = 0
    if not suppress_lines:
        room_lines, room_inlier_mask, suppressed_local_room_cluster_lines = suppress_local_room_cluster(
            room_lines,
            room_inlier_mask,
            light_shadow_lines,
            analysis.image_size,
        )
        if suppressed_local_room_cluster_lines:
            has_structural_geometry = False
            context_room_lines = np.zeros((0, 4), dtype=np.float32)
            context_feature_summary["context_room_lines"] = 0
            context_feature_summary["suppressed_local_room_cluster_lines"] = suppressed_local_room_cluster_lines
            context_feature_summary["local_room_cluster_suppression_reason"] = "too_local_for_room_geometry"

    suppressed_foreground_frame_room_lines = 0
    if not suppress_lines:
        room_lines, room_inlier_mask, suppressed_foreground_frame_room_lines = suppress_dominant_foreground_frame_room_noise(
            room_lines,
            room_inlier_mask,
            light_shadow_lines,
            analysis.foreground_boxes,
            analysis.image_size,
        )
        if suppressed_foreground_frame_room_lines:
            has_structural_geometry = False
            context_room_lines = np.zeros((0, 4), dtype=np.float32)
            context_feature_summary["context_room_lines"] = 0
            context_feature_summary["suppressed_foreground_frame_room_lines"] = suppressed_foreground_frame_room_lines
            context_feature_summary[
                "foreground_frame_room_suppression_reason"
            ] = "dominant_foreground_closeup_frame_lines"

    suppressed_ui_grid_geometry_lines = 0
    if not suppress_lines:
        room_lines, room_inlier_mask, light_shadow_lines, suppressed_ui_grid_geometry_lines = (
            suppress_foreground_ui_grid_geometry_noise(
                room_lines,
                room_inlier_mask,
                light_shadow_lines,
                analysis.image_size,
            )
        )
        if suppressed_ui_grid_geometry_lines:
            has_structural_geometry = False
            context_room_lines = np.zeros((0, 4), dtype=np.float32)
            context_feature_summary["context_room_lines"] = 0
            context_feature_summary["suppressed_ui_grid_geometry_lines"] = suppressed_ui_grid_geometry_lines
            context_feature_summary["ui_grid_geometry_suppression_reason"] = "foreground_device_or_keyboard_grid"

    suppressed_print_barcode_geometry_lines = 0
    if not suppress_lines and not has_structural_geometry:
        room_lines, room_inlier_mask, light_shadow_lines, suppressed_print_barcode_geometry_lines = (
            suppress_foreground_print_barcode_geometry_noise(
                room_lines,
                room_inlier_mask,
                light_shadow_lines,
                analysis.image_size,
            )
        )
        if suppressed_print_barcode_geometry_lines:
            context_room_lines = np.zeros((0, 4), dtype=np.float32)
            context_feature_summary["context_room_lines"] = 0
            context_feature_summary["suppressed_print_barcode_geometry_lines"] = suppressed_print_barcode_geometry_lines
            context_feature_summary["print_barcode_geometry_suppression_reason"] = "foreground_receipt_form_or_barcode_layout"

    suppressed_book_layout_geometry_lines = 0
    if not suppress_lines and not has_structural_geometry:
        room_lines, room_inlier_mask, light_shadow_lines, suppressed_book_layout_geometry_lines = (
            suppress_foreground_book_layout_geometry_noise(
                room_lines,
                room_inlier_mask,
                light_shadow_lines,
                analysis.image_size,
            )
        )
        if suppressed_book_layout_geometry_lines:
            context_room_lines = np.zeros((0, 4), dtype=np.float32)
            context_feature_summary["context_room_lines"] = 0
            context_feature_summary["suppressed_book_layout_geometry_lines"] = suppressed_book_layout_geometry_lines
            context_feature_summary["book_layout_geometry_suppression_reason"] = "foreground_open_book_or_magazine_layout"

    suppressed_windshield_frame_light_lines = 0
    if not suppress_lines and not has_structural_geometry:
        room_lines, room_inlier_mask, light_shadow_lines, suppressed_windshield_frame_light_lines = (
            suppress_foreground_windshield_frame_light_noise(
                room_lines,
                room_inlier_mask,
                light_shadow_lines,
                analysis.display_lines,
                analysis.foreground_boxes,
                analysis.image_size,
            )
        )
        if suppressed_windshield_frame_light_lines:
            context_room_lines = np.zeros((0, 4), dtype=np.float32)
            context_feature_summary["context_room_lines"] = 0
            context_feature_summary["suppressed_windshield_frame_light_lines"] = suppressed_windshield_frame_light_lines
            context_feature_summary["windshield_frame_light_suppression_reason"] = "foreground_car_windshield_frame_lines"

    suppressed_accessory_texture_geometry_lines = 0
    if not suppress_lines:
        room_lines, room_inlier_mask, light_shadow_lines, suppressed_accessory_texture_geometry_lines = (
            suppress_foreground_accessory_texture_geometry_noise(
                room_lines,
                room_inlier_mask,
                light_shadow_lines,
                analysis.display_lines,
                analysis.image_size,
            )
        )
        if suppressed_accessory_texture_geometry_lines:
            has_structural_geometry = False
            context_room_lines = np.zeros((0, 4), dtype=np.float32)
            context_feature_summary["context_room_lines"] = 0
            context_feature_summary["suppressed_accessory_texture_geometry_lines"] = (
                suppressed_accessory_texture_geometry_lines
            )
            context_feature_summary[
                "accessory_texture_geometry_suppression_reason"
            ] = "foreground_clothing_zipper_chain_or_belt_lines"

    suppressed_mesh_lattice_geometry_lines = 0
    if not suppress_lines:
        room_lines, room_inlier_mask, light_shadow_lines, suppressed_mesh_lattice_geometry_lines = (
            suppress_full_frame_mesh_lattice_geometry_noise(
                room_lines,
                room_inlier_mask,
                light_shadow_lines,
                analysis.display_lines,
                analysis.image_size,
            )
        )
        if suppressed_mesh_lattice_geometry_lines:
            has_structural_geometry = False
            context_room_lines = np.zeros((0, 4), dtype=np.float32)
            context_feature_summary["context_room_lines"] = 0
            context_feature_summary["suppressed_mesh_lattice_geometry_lines"] = suppressed_mesh_lattice_geometry_lines
            context_feature_summary["mesh_lattice_geometry_suppression_reason"] = "foreground_wire_mesh_or_grille_lattice"

    if (
        not suppress_lines
        and not has_structural_geometry
        and room_lines.shape[0] > 0
        and light_shadow_lines.shape[0] == 0
        and context_feature_summary.get("context_vp_status") == "weak_convergence"
        and np.asarray(analysis.foreground_boxes, dtype=np.float32).reshape(-1, 4).shape[0] >= 3
    ):
        context_feature_summary["suppressed_foreground_detail_context_lines"] = int(room_lines.shape[0])
        context_feature_summary["foreground_detail_context_suppression_reason"] = "weak_context_lines_on_foreground_detail_closeup"
        room_lines = np.zeros((0, 4), dtype=np.float32)
        room_inlier_mask = np.zeros(0, dtype=bool)
        context_room_lines = np.zeros((0, 4), dtype=np.float32)
        context_feature_summary["context_room_lines"] = 0

    if not suppress_lines and room_lines.shape[0] == 1 and light_shadow_lines.shape[0] == 0:
        context_feature_summary["suppressed_single_overlay_room_line"] = 1
        context_feature_summary["single_overlay_room_suppression_reason"] = "single_line_not_enough_for_room_geometry"
        room_lines = np.zeros((0, 4), dtype=np.float32)
        room_inlier_mask = np.zeros(0, dtype=bool)
        has_structural_geometry = False
        context_room_lines = np.zeros((0, 4), dtype=np.float32)
        context_feature_summary["context_room_lines"] = 0

    context_feature_summary.update(line_coverage_diagnostics("overlay_room", room_lines, analysis.image_size))
    context_feature_summary.update(line_coverage_diagnostics("overlay_light_shadow", light_shadow_lines, analysis.image_size))
    context_feature_summary.update(light_shadow_quality_diagnostics(light_shadow_lines, analysis.image_size, image_path=image_path))
    context_feature_summary.update(
        physical_geometry_quality_diagnostics(
            context_feature_summary,
            has_structural_geometry=has_structural_geometry,
            suppressed_context_room_lines=suppressed_context_room_lines,
        )
    )

    return PhysicalGeometryEvidence(
        has_structural_geometry=has_structural_geometry,
        pre_annotated=pre_annotated,
        natural_texture=natural_texture,
        diagram_scene=diagram_scene,
        suppress_lines=suppress_lines,
        context_room_lines=context_room_lines,
        context_feature_summary=context_feature_summary,
        room_lines=np.asarray(room_lines, dtype=np.float32).reshape(-1, 4),
        room_inlier_mask=np.asarray(room_inlier_mask, dtype=bool).reshape(-1),
        light_shadow_lines=np.asarray(light_shadow_lines, dtype=np.float32).reshape(-1, 4),
    )


def suppress_local_room_cluster(
    room_lines: np.ndarray,
    room_inlier_mask: np.ndarray,
    light_shadow_lines: np.ndarray,
    image_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Drop tiny local line clusters that are not useful scene geometry."""
    room = np.asarray(room_lines, dtype=np.float32).reshape(-1, 4)
    mask = np.asarray(room_inlier_mask, dtype=bool).reshape(-1)
    light = np.asarray(light_shadow_lines, dtype=np.float32).reshape(-1, 4)
    if room.shape[0] < 3 or light.shape[0] > 0:
        return room, mask, 0
    coverage, _bbox = line_spatial_coverage_fraction(room, image_size)
    if coverage >= 0.08:
        return room, mask, 0
    return np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=bool), int(room.shape[0])


def suppress_dominant_foreground_frame_room_noise(
    room_lines: np.ndarray,
    room_inlier_mask: np.ndarray,
    light_shadow_lines: np.ndarray,
    foreground_boxes: np.ndarray,
    image_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Drop close-up face/object frame contours promoted to strict room lines."""
    room = np.asarray(room_lines, dtype=np.float32).reshape(-1, 4)
    mask = np.asarray(room_inlier_mask, dtype=bool).reshape(-1)
    light = np.asarray(light_shadow_lines, dtype=np.float32).reshape(-1, 4)
    foreground = np.asarray(foreground_boxes, dtype=np.float32).reshape(-1, 4)
    if room.shape[0] < 4 or light.shape[0] > 0 or foreground.size == 0:
        return room, mask, 0

    width, height = image_size
    image_area = float(width * height)
    box_areas = (foreground[:, 2] - foreground[:, 0]) * (foreground[:, 3] - foreground[:, 1])
    if not box_areas.size:
        return room, mask, 0
    largest_idx = int(np.argmax(box_areas))
    largest_area = float(box_areas[largest_idx])
    if largest_area < 0.68 * image_area:
        return room, mask, 0

    x1, y1, x2, y2 = [float(v) for v in foreground[largest_idx]]
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)
    dominant_box = (
        max(0.0, x1 - 0.06 * box_w),
        max(0.0, y1 - 0.14 * box_h),
        min(float(width), x2 + 0.06 * box_w),
        min(float(height), y2 + 0.06 * box_h),
    )
    foreground_list = [tuple(map(float, box)) for box in foreground.tolist()]
    expanded_foreground = [dominant_box]
    diag = float(np.hypot(width, height))
    dx = room[:, 2] - room[:, 0]
    dy = room[:, 3] - room[:, 1]
    lengths = np.hypot(dx, dy)
    angles = np.abs(np.degrees(np.arctan2(dy, dx))) % 180.0
    centers = (room[:, :2] + room[:, 2:]) * 0.5
    min_x = np.minimum(room[:, 0], room[:, 2])
    max_x = np.maximum(room[:, 0], room[:, 2])
    min_y = np.minimum(room[:, 1], room[:, 3])
    shallow = np.minimum(angles, np.abs(angles - 180.0)) <= 9.0
    vertical = np.abs(angles - 90.0) <= 9.0

    foreground_like = 0
    top_closeup_lines = 0
    side_closeup_lines = 0
    for idx, line in enumerate(room):
        expanded_fraction = sample_foreground_fraction(line, expanded_foreground)
        touches_border = line_touches_foreground_border(line, foreground_list, tolerance=max(14.0, 0.018 * diag))
        touches_expanded_border = line_touches_foreground_border(
            line,
            expanded_foreground,
            tolerance=max(18.0, 0.022 * diag),
        )
        near_top = bool(
            shallow[idx]
            and lengths[idx] >= max(170.0, 0.14 * diag)
            and min_y[idx] <= max(0.08 * height, y1 + 0.01 * box_h)
            and centers[idx, 1] <= max(0.16 * height, y1 + 0.06 * box_h)
        )
        near_side = bool(
            (vertical[idx] or (65.0 <= angles[idx] <= 115.0))
            and lengths[idx] >= max(150.0, 0.12 * diag)
            and (centers[idx, 0] <= x1 + 0.02 * box_w or centers[idx, 0] >= x2 - 0.02 * box_w)
            and min_x[idx] <= x1 + 0.04 * box_w
        )
        if expanded_fraction >= 0.42 or touches_border or touches_expanded_border or near_top or near_side:
            foreground_like += 1
        if near_top:
            top_closeup_lines += 1
        if near_side:
            side_closeup_lines += 1

    foreground_like_fraction = foreground_like / max(1, room.shape[0])
    closeup_frame_lines = top_closeup_lines + side_closeup_lines
    if foreground_like_fraction < 0.72 or closeup_frame_lines < 3:
        return room, mask, 0
    return np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=bool), int(room.shape[0])


def suppress_foreground_ui_grid_geometry_noise(
    room_lines: np.ndarray,
    room_inlier_mask: np.ndarray,
    light_shadow_lines: np.ndarray,
    image_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Drop foreground device/keyboard grids misread as room plus light."""
    room = np.asarray(room_lines, dtype=np.float32).reshape(-1, 4)
    mask = np.asarray(room_inlier_mask, dtype=bool).reshape(-1)
    light = np.asarray(light_shadow_lines, dtype=np.float32).reshape(-1, 4)
    if room.shape[0] < 4 or light.shape[0] < 4:
        return room, mask, light, 0

    width, height = image_size
    diag = float(np.hypot(width, height))
    room_dx = room[:, 2] - room[:, 0]
    room_dy = room[:, 3] - room[:, 1]
    room_lengths = np.hypot(room_dx, room_dy)
    room_angles = np.abs(np.degrees(np.arctan2(room_dy, room_dx))) % 180.0
    room_shallow = np.minimum(room_angles, np.abs(room_angles - 180.0)) <= 9.0
    long_room_shallow = room_shallow & (room_lengths >= max(170.0, 0.14 * diag))

    light_dx = light[:, 2] - light[:, 0]
    light_dy = light[:, 3] - light[:, 1]
    light_lengths = np.hypot(light_dx, light_dy)
    light_angles = np.abs(np.degrees(np.arctan2(light_dy, light_dx))) % 180.0
    light_shallow = np.minimum(light_angles, np.abs(light_angles - 180.0)) <= 10.0
    light_vertical = np.abs(light_angles - 90.0) <= 10.0
    long_light = light_lengths >= max(75.0, 0.065 * diag)
    long_light_shallow_count = int(np.count_nonzero(light_shallow & long_light))
    long_light_vertical_count = int(np.count_nonzero(light_vertical & long_light))

    if float(np.mean(room_shallow)) < 0.80:
        return room, mask, light, 0
    if int(np.count_nonzero(long_room_shallow)) < 4:
        return room, mask, light, 0
    if long_light_shallow_count < 2 or long_light_vertical_count < 2:
        return room, mask, light, 0

    light_centers = (light[:, :2] + light[:, 2:]) * 0.5
    light_min_x = np.minimum(light[:, 0], light[:, 2])
    light_max_x = np.maximum(light[:, 0], light[:, 2])
    light_min_y = np.minimum(light[:, 1], light[:, 3])
    light_max_y = np.maximum(light[:, 1], light[:, 3])
    light_bbox_width = float(max(light_max_x.max() - light_min_x.min(), 1.0))
    light_bbox_height = float(max(light_max_y.max() - light_min_y.min(), 1.0))
    light_bbox_fraction = (light_bbox_width * light_bbox_height) / max(float(width * height), 1.0)
    light_upper_or_lower_object = float(np.mean((light_centers[:, 1] <= 0.48 * height) | (light_centers[:, 1] >= 0.72 * height)))

    document_page_like = (
        int(np.count_nonzero(long_room_shallow)) >= 3
        and long_light_shallow_count >= 4
        and long_light_vertical_count >= 2
        and light_bbox_fraction >= 0.20
    )
    if not document_page_like and (light_bbox_fraction < 0.24 or light_upper_or_lower_object < 0.70):
        return room, mask, light, 0

    suppressed = int(room.shape[0] + light.shape[0])
    return (
        np.zeros((0, 4), dtype=np.float32),
        np.zeros(0, dtype=bool),
        np.zeros((0, 4), dtype=np.float32),
        suppressed,
    )


def suppress_foreground_print_barcode_geometry_noise(
    room_lines: np.ndarray,
    room_inlier_mask: np.ndarray,
    light_shadow_lines: np.ndarray,
    image_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Drop receipt/form/barcode print layout lines misread as geometry."""
    room = np.asarray(room_lines, dtype=np.float32).reshape(-1, 4)
    mask = np.asarray(room_inlier_mask, dtype=bool).reshape(-1)
    light = np.asarray(light_shadow_lines, dtype=np.float32).reshape(-1, 4)
    if room.shape[0] < 5 or light.shape[0] < 5:
        return room, mask, light, 0

    width, height = image_size
    diag = float(np.hypot(width, height))

    room_dx = room[:, 2] - room[:, 0]
    room_dy = room[:, 3] - room[:, 1]
    room_lengths = np.hypot(room_dx, room_dy)
    room_angles = np.abs(np.degrees(np.arctan2(room_dy, room_dx))) % 180.0
    room_centers = (room[:, :2] + room[:, 2:]) * 0.5
    room_shallow = np.minimum(room_angles, np.abs(room_angles - 180.0)) <= 7.0
    long_room_shallow = room_shallow & (room_lengths >= max(210.0, 0.19 * diag))
    upper_print_rows = long_room_shallow & (room_centers[:, 1] <= 0.42 * height)

    light_dx = light[:, 2] - light[:, 0]
    light_dy = light[:, 3] - light[:, 1]
    light_lengths = np.hypot(light_dx, light_dy)
    light_angles = np.abs(np.degrees(np.arctan2(light_dy, light_dx))) % 180.0
    light_centers = (light[:, :2] + light[:, 2:]) * 0.5
    light_shallow = np.minimum(light_angles, np.abs(light_angles - 180.0)) <= 8.0
    long_light_shallow = light_shallow & (light_lengths >= max(160.0, 0.14 * diag))
    lower_barcode_rows = long_light_shallow & (light_centers[:, 1] >= 0.68 * height)

    if float(np.mean(room_shallow)) < 0.85:
        return room, mask, light, 0
    if int(np.count_nonzero(upper_print_rows)) < 4 or int(np.count_nonzero(lower_barcode_rows)) < 5:
        return room, mask, light, 0

    lower_y = light_centers[lower_barcode_rows, 1]
    if float(lower_y.max() - lower_y.min()) > 0.16 * height:
        return room, mask, light, 0

    room_coverage, _ = line_spatial_coverage_fraction(room, image_size)
    light_coverage, _ = line_spatial_coverage_fraction(light, image_size)
    if room_coverage > 0.30 or light_coverage < 0.28:
        return room, mask, light, 0

    suppressed = int(room.shape[0] + light.shape[0])
    return (
        np.zeros((0, 4), dtype=np.float32),
        np.zeros(0, dtype=bool),
        np.zeros((0, 4), dtype=np.float32),
        suppressed,
    )


def suppress_foreground_book_layout_geometry_noise(
    room_lines: np.ndarray,
    room_inlier_mask: np.ndarray,
    light_shadow_lines: np.ndarray,
    image_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Drop open book/magazine page layout lines misread as room plus light."""
    room = np.asarray(room_lines, dtype=np.float32).reshape(-1, 4)
    mask = np.asarray(room_inlier_mask, dtype=bool).reshape(-1)
    light = np.asarray(light_shadow_lines, dtype=np.float32).reshape(-1, 4)
    if room.shape[0] < 5 or light.shape[0] < 4:
        return room, mask, light, 0

    width, height = image_size
    diag = float(np.hypot(width, height))

    room_dx = room[:, 2] - room[:, 0]
    room_dy = room[:, 3] - room[:, 1]
    room_lengths = np.hypot(room_dx, room_dy)
    room_angles = np.abs(np.degrees(np.arctan2(room_dy, room_dx))) % 180.0
    room_centers = (room[:, :2] + room[:, 2:]) * 0.5
    room_vertical = np.abs(room_angles - 90.0) <= 8.0
    room_shallow = np.minimum(room_angles, np.abs(room_angles - 180.0)) <= 8.0
    long_room_vertical = room_vertical & (room_lengths >= max(260.0, 0.24 * diag))
    long_room_shallow = room_shallow & (room_lengths >= max(210.0, 0.19 * diag))
    left_page_edge_count = int(np.count_nonzero(long_room_vertical & (room_centers[:, 0] <= 0.18 * width)))
    right_page_edge_count = int(np.count_nonzero(long_room_vertical & (room_centers[:, 0] >= 0.82 * width)))
    page_outer_shallow_count = int(
        np.count_nonzero(long_room_shallow & ((room_centers[:, 1] <= 0.16 * height) | (room_centers[:, 1] >= 0.84 * height)))
    )

    light_dx = light[:, 2] - light[:, 0]
    light_dy = light[:, 3] - light[:, 1]
    light_lengths = np.hypot(light_dx, light_dy)
    light_angles = np.abs(np.degrees(np.arctan2(light_dy, light_dx))) % 180.0
    light_centers = (light[:, :2] + light[:, 2:]) * 0.5
    light_vertical = np.abs(light_angles - 90.0) <= 8.0
    light_shallow = np.minimum(light_angles, np.abs(light_angles - 180.0)) <= 8.0
    center_gutter_vertical_count = int(
        np.count_nonzero(
            light_vertical
            & (light_lengths >= max(230.0, 0.21 * diag))
            & (light_centers[:, 0] >= 0.38 * width)
            & (light_centers[:, 0] <= 0.58 * width)
        )
    )
    page_light_shallow_count = int(
        np.count_nonzero(
            light_shallow
            & (light_lengths >= max(90.0, 0.08 * diag))
            & ((light_centers[:, 1] <= 0.14 * height) | (light_centers[:, 1] >= 0.84 * height))
        )
    )

    room_coverage, _ = line_spatial_coverage_fraction(room, image_size)
    light_coverage, _ = line_spatial_coverage_fraction(light, image_size)
    if left_page_edge_count < 2 or right_page_edge_count < 2:
        return room, mask, light, 0
    if page_outer_shallow_count < 1 or center_gutter_vertical_count < 3 or page_light_shallow_count < 1:
        return room, mask, light, 0
    if room_coverage < 0.42 or light_coverage < 0.30:
        return room, mask, light, 0

    suppressed = int(room.shape[0] + light.shape[0])
    return (
        np.zeros((0, 4), dtype=np.float32),
        np.zeros(0, dtype=bool),
        np.zeros((0, 4), dtype=np.float32),
        suppressed,
    )


def suppress_foreground_windshield_frame_light_noise(
    room_lines: np.ndarray,
    room_inlier_mask: np.ndarray,
    light_shadow_lines: np.ndarray,
    display_lines: np.ndarray,
    foreground_boxes: np.ndarray,
    image_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Drop car windshield/dashboard frame lines misread as light/shadow."""
    room = np.asarray(room_lines, dtype=np.float32).reshape(-1, 4)
    mask = np.asarray(room_inlier_mask, dtype=bool).reshape(-1)
    light = np.asarray(light_shadow_lines, dtype=np.float32).reshape(-1, 4)
    display = np.asarray(display_lines, dtype=np.float32).reshape(-1, 4)
    foreground = np.asarray(foreground_boxes, dtype=np.float32).reshape(-1, 4)
    if room.shape[0] > 0 or light.shape[0] < 3 or display.shape[0] > 2 or foreground.size == 0:
        return room, mask, light, 0

    width, height = image_size
    image_area = float(width * height)
    box_areas = (foreground[:, 2] - foreground[:, 0]) * (foreground[:, 3] - foreground[:, 1])
    if not box_areas.size or float(np.max(box_areas)) < 0.45 * image_area:
        return room, mask, light, 0

    diag = float(np.hypot(width, height))
    light_dx = light[:, 2] - light[:, 0]
    light_dy = light[:, 3] - light[:, 1]
    light_lengths = np.hypot(light_dx, light_dy)
    light_angles = np.abs(np.degrees(np.arctan2(light_dy, light_dx))) % 180.0
    light_centers = (light[:, :2] + light[:, 2:]) * 0.5
    vertical = np.abs(light_angles - 90.0) <= 12.0
    long_upper = (light_lengths >= max(140.0, 0.12 * diag)) & (light_centers[:, 1] <= 0.58 * height)
    side_frame = vertical & long_upper & ((light_centers[:, 0] <= 0.13 * width) | (light_centers[:, 0] >= 0.87 * width))
    left_count = int(np.count_nonzero(side_frame & (light_centers[:, 0] <= 0.13 * width)))
    right_count = int(np.count_nonzero(side_frame & (light_centers[:, 0] >= 0.87 * width)))
    if int(np.count_nonzero(side_frame)) < 3 or left_count < 1 or right_count < 1:
        return room, mask, light, 0

    return room, mask, np.zeros((0, 4), dtype=np.float32), int(light.shape[0])


def suppress_foreground_accessory_texture_geometry_noise(
    room_lines: np.ndarray,
    room_inlier_mask: np.ndarray,
    light_shadow_lines: np.ndarray,
    display_lines: np.ndarray,
    image_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Drop clothing/accessory seams, zippers, chains, and belts as geometry."""
    room = np.asarray(room_lines, dtype=np.float32).reshape(-1, 4)
    mask = np.asarray(room_inlier_mask, dtype=bool).reshape(-1)
    light = np.asarray(light_shadow_lines, dtype=np.float32).reshape(-1, 4)
    display = np.asarray(display_lines, dtype=np.float32).reshape(-1, 4)
    if room.shape[0] < 5 or light.shape[0] < 3 or display.shape[0] < 8:
        return room, mask, light, 0

    width, height = image_size
    diag = float(np.hypot(width, height))
    room_dx = room[:, 2] - room[:, 0]
    room_dy = room[:, 3] - room[:, 1]
    room_lengths = np.hypot(room_dx, room_dy)
    room_angles = np.abs(np.degrees(np.arctan2(room_dy, room_dx))) % 180.0
    room_centers = (room[:, :2] + room[:, 2:]) * 0.5
    room_near_horizontal = (room_angles <= 24.0) | (room_angles >= 156.0)
    long_room = room_lengths >= max(125.0, 0.11 * diag)

    light_dx = light[:, 2] - light[:, 0]
    light_dy = light[:, 3] - light[:, 1]
    light_lengths = np.hypot(light_dx, light_dy)
    light_angles = np.abs(np.degrees(np.arctan2(light_dy, light_dx))) % 180.0
    light_near_horizontal = (light_angles <= 24.0) | (light_angles >= 156.0)
    long_light = light_lengths >= max(80.0, 0.07 * diag)

    display_dx = display[:, 2] - display[:, 0]
    display_dy = display[:, 3] - display[:, 1]
    display_lengths = np.hypot(display_dx, display_dy)
    display_angles = np.abs(np.degrees(np.arctan2(display_dy, display_dx))) % 180.0
    display_near_horizontal = (display_angles <= 24.0) | (display_angles >= 156.0)

    room_coverage, _ = line_spatial_coverage_fraction(room, image_size)
    light_coverage, _ = line_spatial_coverage_fraction(light, image_size)
    display_coverage, _ = line_spatial_coverage_fraction(display, image_size)

    if float(np.mean(room_near_horizontal)) < 0.82 or int(np.count_nonzero(long_room)) < 5:
        return room, mask, light, 0
    if float(np.mean(light_near_horizontal & long_light)) < 0.70:
        return room, mask, light, 0
    if int(np.count_nonzero(display_near_horizontal & (display_lengths >= max(80.0, 0.07 * diag)))) < 8:
        return room, mask, light, 0
    if float(np.median(room_centers[:, 1])) > 0.48 * height:
        return room, mask, light, 0
    if room_coverage > 0.18 or light_coverage > 0.24 or display_coverage < 0.26:
        return room, mask, light, 0

    suppressed = int(room.shape[0] + light.shape[0])
    return (
        np.zeros((0, 4), dtype=np.float32),
        np.zeros(0, dtype=bool),
        np.zeros((0, 4), dtype=np.float32),
        suppressed,
    )


def suppress_full_frame_mesh_lattice_geometry_noise(
    room_lines: np.ndarray,
    room_inlier_mask: np.ndarray,
    light_shadow_lines: np.ndarray,
    display_lines: np.ndarray,
    image_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Drop full-frame wire mesh/grille lattices misread as room plus light."""
    room = np.asarray(room_lines, dtype=np.float32).reshape(-1, 4)
    mask = np.asarray(room_inlier_mask, dtype=bool).reshape(-1)
    light = np.asarray(light_shadow_lines, dtype=np.float32).reshape(-1, 4)
    display = np.asarray(display_lines, dtype=np.float32).reshape(-1, 4)
    if room.shape[0] < 4 or light.shape[0] < 6 or display.shape[0] < 8:
        return room, mask, light, 0

    width, height = image_size
    diag = float(np.hypot(width, height))
    room_coverage, _ = line_spatial_coverage_fraction(room, image_size)
    light_coverage, _ = line_spatial_coverage_fraction(light, image_size)
    display_coverage, _ = line_spatial_coverage_fraction(display, image_size)
    if room_coverage < 0.86 or light_coverage < 0.86 or display_coverage < 0.86:
        return room, mask, light, 0

    def line_stats(lines: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        dx = lines[:, 2] - lines[:, 0]
        dy = lines[:, 3] - lines[:, 1]
        lengths = np.hypot(dx, dy)
        angles = np.abs(np.degrees(np.arctan2(dy, dx))) % 180.0
        min_x = np.minimum(lines[:, 0], lines[:, 2])
        max_x = np.maximum(lines[:, 0], lines[:, 2])
        min_y = np.minimum(lines[:, 1], lines[:, 3])
        max_y = np.maximum(lines[:, 1], lines[:, 3])
        return lengths, angles, min_x, max_x, min_y, max_y

    room_lengths, room_angles, room_min_x, room_max_x, room_min_y, room_max_y = line_stats(room)
    light_lengths, light_angles, light_min_x, light_max_x, light_min_y, light_max_y = line_stats(light)
    display_lengths, display_angles, display_min_x, display_max_x, display_min_y, display_max_y = line_stats(display)

    edge_margin_x = 0.025 * width
    edge_margin_y = 0.025 * height

    def edge_touch_fraction(
        min_x: np.ndarray,
        max_x: np.ndarray,
        min_y: np.ndarray,
        max_y: np.ndarray,
        lengths: np.ndarray,
    ) -> float:
        touches = (
            (min_x <= edge_margin_x)
            | (max_x >= width - edge_margin_x)
            | (min_y <= edge_margin_y)
            | (max_y >= height - edge_margin_y)
        ) & (lengths >= max(160.0, 0.14 * diag))
        return float(np.mean(touches)) if touches.size else 0.0

    if edge_touch_fraction(room_min_x, room_max_x, room_min_y, room_max_y, room_lengths) < 0.75:
        return room, mask, light, 0
    if edge_touch_fraction(light_min_x, light_max_x, light_min_y, light_max_y, light_lengths) < 0.75:
        return room, mask, light, 0

    light_axis_distance = np.minimum.reduce([light_angles, np.abs(light_angles - 90.0), np.abs(light_angles - 180.0)])
    light_oblique = (light_axis_distance >= 12.0) & (light_lengths >= max(180.0, 0.16 * diag))
    if int(np.count_nonzero(light_oblique)) < 5:
        return room, mask, light, 0
    dominant_angle = float(np.median(light_angles[light_oblique]))
    angle_delta = np.abs(((light_angles - dominant_angle + 90.0) % 180.0) - 90.0)
    repeated_oblique_light = light_oblique & (angle_delta <= 4.5)
    if int(np.count_nonzero(repeated_oblique_light)) < 5:
        return room, mask, light, 0

    display_axis_distance = np.minimum.reduce(
        [display_angles, np.abs(display_angles - 90.0), np.abs(display_angles - 180.0)]
    )
    display_axis_long = (display_axis_distance <= 6.0) & (display_lengths >= max(130.0, 0.12 * diag))
    display_repeated_oblique = (
        np.abs(((display_angles - dominant_angle + 90.0) % 180.0) - 90.0) <= 5.5
    ) & (display_lengths >= max(150.0, 0.14 * diag))
    if int(np.count_nonzero(display_axis_long)) < 2 or int(np.count_nonzero(display_repeated_oblique)) < 3:
        return room, mask, light, 0

    suppressed = int(room.shape[0] + light.shape[0])
    return (
        np.zeros((0, 4), dtype=np.float32),
        np.zeros(0, dtype=bool),
        np.zeros((0, 4), dtype=np.float32),
        suppressed,
    )


def physical_geometry_quality_diagnostics(
    summary: dict[str, Any],
    *,
    has_structural_geometry: bool,
    suppressed_context_room_lines: int,
) -> dict[str, Any]:
    room_count = int(summary.get("overlay_room_lines") or 0)
    room_coverage = float(summary.get("overlay_room_coverage_fraction") or 0.0)
    context_status = summary.get("context_vp_status")

    if has_structural_geometry and room_count >= 4 and room_coverage >= 0.12:
        room_quality = "strict"
    elif room_count >= 3 and context_status in {"coherent", "partial_convergence", "weak_convergence"} and room_coverage >= 0.10:
        room_quality = "context"
    elif room_count >= 2 and context_status == "single_direction":
        room_quality = "single_direction_context"
    elif suppressed_context_room_lines > 0:
        room_quality = "suppressed_single_line"
    elif room_count > 0:
        room_quality = "weak"
    else:
        room_quality = "none"

    light_count = int(summary.get("overlay_light_shadow_lines") or 0)
    light_length = float(summary.get("overlay_light_shadow_median_length_fraction") or 0.0)
    light_support = float(summary.get("overlay_light_shadow_median_support") or 0.0)
    light_shadow = float(summary.get("overlay_light_shadow_median_shadow_score") or 0.0)
    light_luminance = float(summary.get("overlay_light_shadow_median_luminance_delta") or 0.0)
    light_coverage = float(summary.get("overlay_light_shadow_coverage_fraction") or 0.0)
    light_min_length = 0.10 if light_count >= 2 else 0.075
    strong_light = (
        light_count > 0
        and light_length >= light_min_length
        and light_support >= 0.55
        and light_shadow >= 76.0
        and light_luminance >= 58.0
    )
    broad_supported_light = (
        light_count >= 2
        and light_length >= 0.18
        and light_support >= 0.60
        and light_shadow >= 60.0
        and light_luminance >= 58.0
        and light_coverage >= 0.035
    )
    strong_light = strong_light or broad_supported_light
    if light_count >= 2 and strong_light:
        light_quality = "strong"
    elif light_count == 1 and strong_light:
        light_quality = "single_strong"
    elif light_count > 0:
        light_quality = "weak"
    else:
        light_quality = "none"

    if room_quality in {"strict", "context"} and light_quality in {"strong", "single_strong"}:
        physical_quality = "room_and_light"
    elif room_quality in {"strict", "context"}:
        physical_quality = "room"
    elif light_quality in {"strong", "single_strong"}:
        physical_quality = "light_shadow"
    elif room_quality in {"single_direction_context", "weak"} or light_quality == "weak":
        physical_quality = "weak"
    else:
        physical_quality = "none"

    return {
        "room_evidence_quality": room_quality,
        "light_shadow_evidence_quality": light_quality,
        "physical_geometry_evidence_quality": physical_quality,
    }


def line_coverage_diagnostics(prefix: str, lines: np.ndarray, image_size: tuple[int, int]) -> dict[str, Any]:
    room_lines = np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    coverage, bbox = line_spatial_coverage_fraction(room_lines, image_size)
    return {
        f"{prefix}_lines": int(room_lines.shape[0]),
        f"{prefix}_coverage_fraction": coverage,
        f"{prefix}_bbox_xyxy": bbox,
    }


def line_spatial_coverage_fraction(lines: np.ndarray, image_size: tuple[int, int]) -> tuple[float, list[int]]:
    room_lines = np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    if room_lines.size == 0:
        return 0.0, [0, 0, 0, 0]
    width, height = image_size
    min_x = float(np.min(room_lines[:, [0, 2]]))
    max_x = float(np.max(room_lines[:, [0, 2]]))
    min_y = float(np.min(room_lines[:, [1, 3]]))
    max_y = float(np.max(room_lines[:, [1, 3]]))
    x1 = int(round(np.clip(min_x, 0.0, max(0.0, width - 1.0))))
    x2 = int(round(np.clip(max_x, 0.0, max(0.0, width - 1.0))))
    y1 = int(round(np.clip(min_y, 0.0, max(0.0, height - 1.0))))
    y2 = int(round(np.clip(max_y, 0.0, max(0.0, height - 1.0))))
    coverage = ((x2 - x1) / max(float(width), 1.0)) * ((y2 - y1) / max(float(height), 1.0))
    return round(float(np.clip(coverage, 0.0, 1.0)), 4), [x1, y1, x2, y2]


def light_shadow_quality_diagnostics(
    lines: np.ndarray,
    image_size: tuple[int, int],
    image_path: Path | None = None,
) -> dict[str, Any]:
    light = np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    if light.size == 0:
        return {
            "overlay_light_shadow_median_length_fraction": 0.0,
            "overlay_light_shadow_median_support": 0.0,
            "overlay_light_shadow_median_shadow_score": 0.0,
            "overlay_light_shadow_median_luminance_delta": 0.0,
            "overlay_light_shadow_median_chroma_delta": 0.0,
        }

    width, height = image_size
    diag = float(np.hypot(width, height))
    lengths = np.hypot(light[:, 2] - light[:, 0], light[:, 3] - light[:, 1])
    summary: dict[str, Any] = {
        "overlay_light_shadow_median_length_fraction": round(float(np.median(lengths / max(diag, 1.0))), 4),
    }
    if image_path is None:
        return summary

    try:
        import cv2
    except Exception:
        return summary
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        return summary
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    supports: list[float] = []
    shadow_scores: list[float] = []
    luminance_deltas: list[float] = []
    chroma_deltas: list[float] = []
    for line in light:
        _contrast, support = line_normal_contrast_stats(gray, line)
        luminance_delta, chroma_delta = line_luminance_chroma_delta(image_bgr, line)
        supports.append(float(support))
        shadow_scores.append(float(line_shadow_boundary_score(gray, line)))
        luminance_deltas.append(float(luminance_delta))
        chroma_deltas.append(float(chroma_delta))
    summary.update(
        {
            "overlay_light_shadow_median_support": round(float(np.median(supports)), 3),
            "overlay_light_shadow_median_shadow_score": round(float(np.median(shadow_scores)), 1),
            "overlay_light_shadow_median_luminance_delta": round(float(np.median(luminance_deltas)), 1),
            "overlay_light_shadow_median_chroma_delta": round(float(np.median(chroma_deltas)), 1),
        }
    )
    return summary


def has_enough_structural_geometry(analysis: VanishingPointAnalysis) -> bool:
    if analysis.lines.shape[0] < 6:
        return False
    if analysis.lines.shape[0] >= 25 and int(analysis.inlier_mask.sum()) >= 6:
        return True
    if analysis.lines.shape[0] >= 6 and int(analysis.inlier_mask.sum()) >= 3 and analysis.weighted_inlier_ratio >= 0.60:
        return True
    if int(analysis.inlier_mask.sum()) < 4:
        return False
    if analysis.weighted_inlier_ratio < 0.45 and analysis.inlier_ratio < 0.34:
        return False
    return True


def select_structural_room_lines_for_overlay(
    display_lines: np.ndarray,
    display_inlier_mask: np.ndarray,
    image_size: tuple[int, int],
    max_lines: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep representative long lines for the user-facing VP overlay."""
    lines = np.asarray(display_lines, dtype=np.float32).reshape(-1, 4)
    if lines.size == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=bool)
    mask = np.asarray(display_inlier_mask, dtype=bool).reshape(-1)
    if mask.size != lines.shape[0]:
        mask = np.zeros(lines.shape[0], dtype=bool)
    width, height = image_size
    diag = float(np.hypot(width, height))
    dx = lines[:, 2] - lines[:, 0]
    dy = lines[:, 3] - lines[:, 1]
    lengths = np.hypot(dx, dy)
    min_x = np.minimum(lines[:, 0], lines[:, 2])
    max_x = np.maximum(lines[:, 0], lines[:, 2])
    min_y = np.minimum(lines[:, 1], lines[:, 3])
    max_y = np.maximum(lines[:, 1], lines[:, 3])
    angles = np.abs(np.degrees(np.arctan2(dy, dx))) % 180.0
    near_vertical = np.abs(angles - 90.0) <= 8.0
    near_horizontal = np.minimum(angles, np.abs(angles - 180.0)) <= 8.0
    edge_touch_count = (
        (min_x <= 0.018 * width).astype(int)
        + (max_x >= 0.982 * width).astype(int)
        + (min_y <= 0.018 * height).astype(int)
        + (max_y >= 0.982 * height).astype(int)
    )
    long_enough = lengths >= max(145.0, 0.078 * diag)
    upper_oblique_crop_context = (
        (~near_vertical)
        & (~near_horizontal)
        & (max_y <= 0.36 * height)
        & (lengths >= max(125.0, 0.064 * diag))
    )
    crop_fragment = (edge_touch_count >= 1) & (lengths < max(220.0, 0.12 * diag)) & (~upper_oblique_crop_context)
    short_axis_fragment = (near_vertical | near_horizontal) & (edge_touch_count >= 1) & (lengths < max(180.0, 0.095 * diag))
    keep = long_enough & (~crop_fragment) & (~short_axis_fragment)
    selected = np.where(keep)[0]
    if selected.size < min(4, lines.shape[0]):
        relaxed = (
            (lengths >= max(125.0, 0.064 * diag))
            & (~crop_fragment)
            & (~short_axis_fragment | (lengths >= max(205.0, 0.100 * diag)))
        )
        relaxed_selected = np.where(relaxed)[0]
        if relaxed_selected.size:
            selected = relaxed_selected[np.argsort(-lengths[relaxed_selected])[:max_lines]]
        else:
            selected = np.argsort(-lengths)[: min(1, lines.shape[0])]
    else:
        selected = selected[np.argsort(-lengths[selected])[:max_lines]]
    selected_lines, selected_mask = suppress_duplicate_overlay_lines(
        lines[selected],
        mask[selected],
        width,
        height,
        max_lines=max_lines,
        limit_crop_regions_only=True,
    )
    return selected_lines.astype(np.float32), selected_mask.astype(bool)


def select_context_room_lines_for_review(
    display_lines: np.ndarray,
    analysis_lines: np.ndarray,
    image_size: tuple[int, int],
    max_lines: int = 5,
    foreground_boxes: np.ndarray | None = None,
    image_path: Path | None = None,
) -> np.ndarray:
    """Keep a few high-confidence background lines when VP fitting is unavailable.

    These lines are not used as evidence for or against generation. They are
    shown only so the user can see what hard room geometry was detected while
    the module honestly reports that there are too few depth lines for a
    vanishing-point check.
    """
    candidates = []
    for line_set in (analysis_lines, display_lines):
        arr = np.asarray(line_set, dtype=np.float32).reshape(-1, 4)
        if arr.size:
            candidates.append(arr)
    if not candidates:
        return np.zeros((0, 4), dtype=np.float32)
    room_lines = np.concatenate(candidates, axis=0).astype(np.float32)
    width, height = image_size
    diag = float(np.hypot(width, height))
    dx = room_lines[:, 2] - room_lines[:, 0]
    dy = room_lines[:, 3] - room_lines[:, 1]
    lengths = np.hypot(dx, dy)
    angles = np.abs(np.degrees(np.arctan2(dy, dx))) % 180.0
    horizontal = np.minimum(angles, np.abs(angles - 180.0)) <= 7.0
    vertical = np.abs(angles - 90.0) <= 8.0
    centers = (room_lines[:, :2] + room_lines[:, 2:]) * 0.5
    long_enough = lengths >= max(95.0, 0.075 * diag)
    top_or_side = (centers[:, 1] <= 0.42 * height) | (centers[:, 0] <= 0.18 * width) | (centers[:, 0] >= 0.78 * width)
    min_x = np.minimum(room_lines[:, 0], room_lines[:, 2])
    max_x = np.maximum(room_lines[:, 0], room_lines[:, 2])
    min_y = np.minimum(room_lines[:, 1], room_lines[:, 3])
    max_y = np.maximum(room_lines[:, 1], room_lines[:, 3])
    edge_touch_count = (
        (min_x <= 0.018 * width).astype(int)
        + (max_x >= 0.982 * width).astype(int)
        + (min_y <= 0.018 * height).astype(int)
        + (max_y >= 0.982 * height).astype(int)
    )
    oblique = ~(horizontal | vertical)
    oblique_exits_frame = oblique & (lengths >= 0.11 * diag) & (edge_touch_count <= 2)
    not_border = (edge_touch_count <= 1) | oblique_exits_frame
    border_like = (
        ((min_x <= 0.018 * width) | (max_x >= 0.982 * width)) & (vertical | (lengths < 0.11 * diag))
    ) | (
        ((min_y <= 0.018 * height) | (max_y >= 0.982 * height)) & (horizontal | (lengths < 0.11 * diag))
    )
    quiet_side_vertical = quiet_background_side_vertical_mask(room_lines, image_size, image_path)
    strong_side_vertical = strong_background_side_vertical_mask(room_lines, image_size, image_path)
    side_vertical_review = (
        vertical
        & ((centers[:, 0] <= 0.14 * width) | (centers[:, 0] >= 0.90 * width))
        & (min_x >= 0.006 * width)
        & (max_x <= 0.994 * width)
        & (min_y >= 0.00 * height)
        & (max_y <= 0.92 * height)
        & (centers[:, 1] <= 0.72 * height)
        & (lengths >= max(150.0, 0.13 * diag))
    )
    side_vertical_review &= ~light_like_side_vertical_mask(room_lines, side_vertical_review, image_path)
    interior_support = (
        (min_x <= 0.88 * width)
        & (max_x >= 0.12 * width)
        & (min_y <= 0.88 * height)
        & (max_y >= 0.04 * height)
    )
    short_top_center_horizontal = (
        horizontal
        & (centers[:, 0] >= 0.24 * width)
        & (centers[:, 0] <= 0.76 * width)
        & (centers[:, 1] <= 0.22 * height)
        & (lengths < 0.12 * diag)
    )
    frame_touch = (
        (min_x <= 0.025 * width)
        | (max_x >= 0.975 * width)
        | (min_y <= 0.025 * height)
    )
    frame_background_stub = (
        frame_touch
        & top_or_side
        & (centers[:, 1] <= 0.16 * height)
        & (~vertical)
        & (~short_top_center_horizontal)
        & (lengths >= max(120.0, 0.065 * diag))
    )
    keep = long_enough & top_or_side & not_border & (~border_like) & interior_support & (
        horizontal | vertical | oblique_exits_frame | (lengths >= 0.11 * diag)
    )
    keep &= ~short_top_center_horizontal
    keep |= long_enough & top_or_side & quiet_side_vertical
    keep |= long_enough & top_or_side & strong_side_vertical
    keep |= side_vertical_review
    keep |= frame_background_stub
    lower_side_vertical = (
        vertical
        & ((centers[:, 0] <= 0.16 * width) | (centers[:, 0] >= 0.84 * width))
        & (min_y > 0.34 * height)
        & (centers[:, 1] > 0.46 * height)
    )
    keep &= ~lower_side_vertical
    selected = np.where(keep)[0]
    if selected.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    foreground = (
        [tuple(map(float, box)) for box in np.asarray(foreground_boxes, dtype=np.float32).reshape(-1, 4)]
        if foreground_boxes is not None and np.asarray(foreground_boxes).size
        else []
    )
    if foreground:
        strict_foreground_border_filter = any(
            (x2 - x1) * (y2 - y1) >= 0.24 * width * height and y2 >= 0.48 * height
            for x1, y1, x2, y2 in foreground
        )
        clean_indices = []
        border_tolerance = max(10.0, 0.012 * diag)
        for idx in selected.tolist():
            line = room_lines[idx]
            foreground_fraction = sample_foreground_fraction(line, foreground)
            if foreground_fraction > 0.12:
                continue
            clipped_background_segment = (
                foreground_fraction <= 0.01
                and lengths[idx] >= max(170.0, 0.150 * diag)
                and centers[idx, 1] <= 0.34 * height
                and not bool(vertical[idx])
            )
            if (
                strict_foreground_border_filter
                and line_touches_foreground_border(line, foreground, tolerance=border_tolerance)
                and not clipped_background_segment
                and not bool(frame_background_stub[idx])
                and not bool(quiet_side_vertical[idx])
                and not bool(strong_side_vertical[idx])
                and not bool(side_vertical_review[idx])
            ):
                continue
            clean_indices.append(idx)
        selected = np.asarray(clean_indices, dtype=int)
        if selected.size == 0:
            return np.zeros((0, 4), dtype=np.float32)
    candidate_limit = min(selected.size, max(max_lines * 3, max_lines))
    order = selected[np.argsort(-lengths[selected])[:candidate_limit]]
    return suppress_duplicate_context_lines(room_lines[order], width, height, max_lines=max_lines)


def context_vanishing_point_diagnostics(lines: np.ndarray, image_size: tuple[int, int]) -> dict[str, Any]:
    room_lines = np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    width, height = image_size
    if room_lines.shape[0] < 3:
        return {
            "context_vp_status": "too_few_lines",
            "context_vp_line_count": int(room_lines.shape[0]),
        }

    diag = float(np.hypot(width, height))
    line_models = homogeneous_lines(room_lines)
    lengths = np.linalg.norm(room_lines[:, :2] - room_lines[:, 2:], axis=1)
    directions = room_lines[:, 2:] - room_lines[:, :2]
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    directions = np.divide(directions, norms, out=np.zeros_like(directions), where=norms > 0)

    candidates: list[tuple[float, float, float]] = []
    for i in range(room_lines.shape[0]):
        for j in range(i + 1, room_lines.shape[0]):
            angle_weight = abs(float(directions[i, 0] * directions[j, 1] - directions[i, 1] * directions[j, 0]))
            if angle_weight < 0.10:
                continue
            intersection = np.cross(line_models[i], line_models[j])
            if abs(intersection[2]) < 1e-6:
                continue
            x = float(intersection[0] / intersection[2])
            y = float(intersection[1] / intersection[2])
            if not (-1.5 * width <= x <= 2.5 * width and -1.5 * height <= y <= 2.5 * height):
                continue
            candidates.append((x, y, float(np.sqrt(max(lengths[i], 1.0) * max(lengths[j], 1.0)) * angle_weight)))

    if len(candidates) < 3:
        return {
            "context_vp_status": "single_direction",
            "context_vp_line_count": int(room_lines.shape[0]),
            "context_vp_candidate_intersections": int(len(candidates)),
        }

    threshold = max(18.0, 0.035 * diag)
    weights = np.maximum(lengths, 1.0)
    total_weight = float(weights.sum())
    best: tuple[float, float, float, np.ndarray, float] | None = None
    for x, y, _candidate_weight in sorted(candidates, key=lambda item: item[2], reverse=True)[:300]:
        distances = point_line_distances(line_models, (x, y))
        mask = distances <= threshold
        weighted_agreement = float(weights[mask].sum() / max(total_weight, 1.0))
        median_error = float(np.median(distances[mask])) if mask.any() else float("inf")
        score = weighted_agreement - 0.12 * min(median_error / max(threshold, 1e-6), 2.0)
        if best is None or score > best[0]:
            best = (score, x, y, mask, median_error)

    if best is None:
        return {
            "context_vp_status": "single_direction",
            "context_vp_line_count": int(room_lines.shape[0]),
            "context_vp_candidate_intersections": int(len(candidates)),
        }

    _score, x, y, mask, median_error = best
    inlier_count = int(mask.sum())
    weighted_agreement = float(weights[mask].sum() / max(total_weight, 1.0))
    median_error_fraction = float(median_error / max(diag, 1.0)) if np.isfinite(median_error) else 1.0
    line_count = int(room_lines.shape[0])
    if inlier_count >= max(4, int(np.ceil(0.66 * line_count))) and weighted_agreement >= 0.72 and median_error_fraction <= 0.030:
        status = "coherent"
    elif inlier_count >= 3 and weighted_agreement >= 0.55 and median_error_fraction <= 0.050:
        status = "partial_convergence"
    else:
        status = "weak_convergence"

    return {
        "context_vp_status": status,
        "context_vp_line_count": line_count,
        "context_vp_inlier_lines": inlier_count,
        "context_vp_outlier_lines": max(0, line_count - inlier_count),
        "context_vp_weighted_agreement": round(weighted_agreement, 3),
        "context_vp_median_error_fraction": round(median_error_fraction, 4),
        "context_vp_candidate_intersections": int(len(candidates)),
        "context_vp_xy": [round(float(x), 2), round(float(y), 2)],
        "context_vp_fake_probability": (
            0.62 if status == "weak_convergence" and line_count >= 4 and max(0, line_count - inlier_count) >= 2 else None
        ),
    }


def light_like_side_vertical_mask(lines: np.ndarray, candidate_mask: np.ndarray, image_path: Path | None) -> np.ndarray:
    room_lines = np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    mask = np.zeros(room_lines.shape[0], dtype=bool)
    if room_lines.size == 0 or image_path is None or not np.any(candidate_mask):
        return mask
    try:
        import cv2
    except Exception:
        return mask
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        return mask
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    for idx in np.where(candidate_mask)[0]:
        line = room_lines[idx]
        shadow_score = line_shadow_boundary_score(gray, line)
        luminance_delta, chroma_delta = line_luminance_chroma_delta(image_bgr, line)
        _contrast, support = line_normal_contrast_stats(gray, line)
        if (
            shadow_score >= 74.0
            and luminance_delta >= 45.0
            and support >= 0.42
            and chroma_delta <= max(50.0, luminance_delta * 0.65)
        ):
            mask[idx] = True
    return mask


def strong_background_side_vertical_mask(
    lines: np.ndarray,
    image_size: tuple[int, int],
    image_path: Path | None,
) -> np.ndarray:
    room_lines = np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    if room_lines.size == 0 or image_path is None:
        return np.zeros(room_lines.shape[0], dtype=bool)
    try:
        import cv2
    except Exception:
        return np.zeros(room_lines.shape[0], dtype=bool)
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        return np.zeros(room_lines.shape[0], dtype=bool)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    width, height = image_size
    if gray.shape[:2] != (height, width):
        return np.zeros(room_lines.shape[0], dtype=bool)

    diag = float(np.hypot(width, height))
    dx = room_lines[:, 2] - room_lines[:, 0]
    dy = room_lines[:, 3] - room_lines[:, 1]
    lengths = np.hypot(dx, dy)
    angles = np.abs(np.degrees(np.arctan2(dy, dx))) % 180.0
    centers = (room_lines[:, :2] + room_lines[:, 2:]) * 0.5
    min_x = np.minimum(room_lines[:, 0], room_lines[:, 2])
    max_x = np.maximum(room_lines[:, 0], room_lines[:, 2])
    min_y = np.minimum(room_lines[:, 1], room_lines[:, 3])
    max_y = np.maximum(room_lines[:, 1], room_lines[:, 3])
    vertical = np.abs(angles - 90.0) <= 8.0
    side_zone = (centers[:, 0] <= 0.10 * width) | (centers[:, 0] >= 0.90 * width)
    not_exact_crop_edge = (min_x >= 0.006 * width) & (max_x <= 0.994 * width)
    upper_middle_span = (min_y >= 0.10 * height) & (max_y <= 0.86 * height)
    long_side = (
        vertical
        & side_zone
        & not_exact_crop_edge
        & upper_middle_span
        & (lengths >= max(150.0, 0.13 * diag))
    )
    if not np.any(long_side):
        return np.zeros(room_lines.shape[0], dtype=bool)

    keep = np.zeros(room_lines.shape[0], dtype=bool)
    for idx in np.where(long_side)[0]:
        line = room_lines[idx]
        contrast, support = line_normal_contrast_stats(gray, line)
        luminance_delta, chroma_delta = line_luminance_chroma_delta(image_bgr, line)
        if (
            contrast >= 24.0
            and support >= 0.70
            and luminance_delta <= 80.0
            and chroma_delta <= max(66.0, luminance_delta * 1.7)
        ):
            keep[idx] = True
    return keep


def quiet_background_side_vertical_mask(
    lines: np.ndarray,
    image_size: tuple[int, int],
    image_path: Path | None,
) -> np.ndarray:
    room_lines = np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    if room_lines.size == 0 or image_path is None:
        return np.zeros(room_lines.shape[0], dtype=bool)
    try:
        import cv2
    except Exception:
        return np.zeros(room_lines.shape[0], dtype=bool)
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        return np.zeros(room_lines.shape[0], dtype=bool)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    width, height = image_size
    if gray.shape[:2] != (height, width):
        return np.zeros(room_lines.shape[0], dtype=bool)

    diag = float(np.hypot(width, height))
    dx = room_lines[:, 2] - room_lines[:, 0]
    dy = room_lines[:, 3] - room_lines[:, 1]
    lengths = np.hypot(dx, dy)
    angles = np.abs(np.degrees(np.arctan2(dy, dx))) % 180.0
    centers = (room_lines[:, :2] + room_lines[:, 2:]) * 0.5
    vertical = np.abs(angles - 90.0) <= 8.0
    side_zone = (centers[:, 0] <= 0.12 * width) | (centers[:, 0] >= 0.86 * width)
    long_side = vertical & side_zone & (lengths >= max(140.0, 0.14 * diag))
    if not np.any(long_side):
        return np.zeros(room_lines.shape[0], dtype=bool)

    keep = np.zeros(room_lines.shape[0], dtype=bool)
    for idx in np.where(long_side)[0]:
        line = room_lines[idx]
        luminance_delta, chroma_delta = line_luminance_chroma_delta(image_bgr, line)
        contrast, support = line_normal_contrast_stats(gray, line)
        if (
            luminance_delta <= 42.0
            and chroma_delta <= 45.0
            and contrast >= 10.0
            and support >= 0.65
        ):
            keep[idx] = True
    return keep


def suppress_duplicate_context_lines(lines: np.ndarray, width: int, height: int, max_lines: int) -> np.ndarray:
    filtered_lines, _filtered_mask = suppress_duplicate_overlay_lines(
        lines,
        np.zeros(np.asarray(lines, dtype=np.float32).reshape(-1, 4).shape[0], dtype=bool),
        width,
        height,
        max_lines=max_lines,
        limit_crop_regions_only=False,
    )
    return filtered_lines


def suppress_duplicate_overlay_lines(
    lines: np.ndarray,
    inlier_mask: np.ndarray,
    width: int,
    height: int,
    max_lines: int,
    limit_crop_regions_only: bool,
) -> tuple[np.ndarray, np.ndarray]:
    room_lines = np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    if room_lines.size == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=bool)
    mask = np.asarray(inlier_mask, dtype=bool).reshape(-1)
    if mask.size != room_lines.shape[0]:
        mask = np.zeros(room_lines.shape[0], dtype=bool)
    diag = float(np.hypot(width, height))
    kept: list[np.ndarray] = []
    kept_masks: list[bool] = []
    region_counts: dict[str, int] = {}
    for line, is_inlier in zip(room_lines, mask, strict=False):
        direction = line_direction(line)
        normal = np.array([-direction[1], direction[0]], dtype=np.float32)
        point = line[:2].astype(np.float32)
        duplicate = False
        for other in kept:
            other_direction = line_direction(other)
            angle_delta = abs(float(direction[0] * other_direction[1] - direction[1] * other_direction[0]))
            if angle_delta > np.sin(np.deg2rad(4.0)):
                continue
            distance = abs(float((other[:2].astype(np.float32) - point) @ normal))
            if distance <= max(8.0, 0.008 * diag):
                duplicate = True
                break
        if duplicate:
            continue
        region = context_line_region_key(line, width, height)
        if region_counts.get(region, 0) >= overlay_line_region_limit(region, crop_regions_only=limit_crop_regions_only):
            continue
        kept.append(line.astype(np.float32))
        kept_masks.append(bool(is_inlier))
        region_counts[region] = region_counts.get(region, 0) + 1
        if len(kept) >= max_lines:
            break
    if not kept:
        return np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=bool)
    return np.asarray(kept, dtype=np.float32), np.asarray(kept_masks, dtype=bool)


def context_line_region_key(line: np.ndarray, width: int, height: int) -> str:
    x1, y1, x2, y2 = [float(v) for v in np.asarray(line, dtype=np.float32).reshape(4)]
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    min_x = min(x1, x2)
    max_x = max(x1, x2)
    max_y = max(y1, y2)
    angle = abs(float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))) % 180.0
    horizontal = min(angle, abs(angle - 180.0)) <= 7.0
    vertical = abs(angle - 90.0) <= 8.0
    if not horizontal and not vertical and min_x <= 0.05 * width and max_x <= 0.34 * width and max_y <= 0.36 * height:
        return "top_left_oblique_crop"
    if not horizontal and not vertical and max_x >= 0.95 * width and min_x >= 0.66 * width and max_y <= 0.36 * height:
        return "top_right_oblique_crop"
    if vertical and cx <= 0.16 * width:
        return "left_vertical"
    if vertical and cx >= 0.84 * width:
        return "right_vertical"
    if cy <= 0.22 * height:
        return "upper_background"
    return "scene"


def context_line_region_limit(region: str) -> int:
    if region in {"top_left_oblique_crop", "top_right_oblique_crop"}:
        return 1
    return 3


def overlay_line_region_limit(region: str, *, crop_regions_only: bool) -> int:
    if crop_regions_only and region not in {"top_left_oblique_crop", "top_right_oblique_crop"}:
        return 999
    return context_line_region_limit(region)


def line_direction(line: np.ndarray) -> np.ndarray:
    direction = np.asarray([line[2] - line[0], line[3] - line[1]], dtype=np.float32)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        return np.asarray([1.0, 0.0], dtype=np.float32)
    return direction / norm


def analysis_feature_summary(analysis: VanishingPointAnalysis) -> dict[str, Any]:
    width, height = analysis.image_size
    return {
        "vanishing_point_xy": [round(analysis.vanishing_point[0], 2), round(analysis.vanishing_point[1], 2)],
        "image_size": [width, height],
        "num_structural_lines": int(analysis.lines.shape[0]),
        "num_inlier_lines": int(analysis.inlier_mask.sum()),
        "num_light_shadow_lines": int(analysis.light_shadow_lines.shape[0]),
        "inlier_ratio": analysis.inlier_ratio,
        "weighted_inlier_ratio": analysis.weighted_inlier_ratio,
        "median_line_error_fraction": analysis.median_line_error_fraction,
        "intersections_used": analysis.intersections_used,
        **analysis.extraction_meta,
    }


def display_structural_lines(
    image_path: Path,
    lines: np.ndarray,
    inlier_mask: np.ndarray,
    image_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    if lines.size == 0:
        return lines, inlier_mask
    width, height = image_size
    centers = (lines[:, :2] + lines[:, 2:]) / 2.0
    lengths = np.linalg.norm(lines[:, :2] - lines[:, 2:], axis=1)
    dx = lines[:, 2] - lines[:, 0]
    dy = lines[:, 3] - lines[:, 1]
    angles = np.abs(np.degrees(np.arctan2(dy, dx))) % 180.0
    near_vertical = np.abs(angles - 90.0) <= 12.0
    diag = float(np.hypot(width, height))
    long_enough = lengths >= max(35.0, 0.026 * diag)
    top_zone = centers[:, 1] <= 0.22 * height
    side_zone = ((centers[:, 0] <= 0.18 * width) | (centers[:, 0] >= 0.72 * width)) & (
        (centers[:, 1] <= 0.55 * height) | near_vertical
    )
    background_zone = top_zone | side_zone
    keep = long_enough & background_zone
    foreground_boxes = detect_foreground_face_boxes(image_path, image_size)
    for x1, y1, x2, y2 in foreground_boxes:
        inside = (centers[:, 0] >= x1) & (centers[:, 0] <= x2) & (centers[:, 1] >= y1) & (centers[:, 1] <= y2)
        keep &= ~inside
    if int(keep.sum()) < 6:
        order = np.argsort(-lengths)[: min(18, lines.shape[0])]
        keep = np.zeros(lines.shape[0], dtype=bool)
        keep[order] = True
    selected = np.where(keep)[0]
    order = selected[np.argsort(-lengths[selected])[:36]]
    return lines[order].astype(np.float32), inlier_mask[order]


def detect_foreground_face_boxes(image_path: Path, image_size: tuple[int, int]) -> list[tuple[float, float, float, float]]:
    try:
        import cv2
    except Exception:
        return []
    image = cv2.imread(str(image_path))
    if image is None:
        return []
    original_h, original_w = image.shape[:2]
    target_w, target_h = image_size
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(100, 100))
    boxes: list[tuple[float, float, float, float]] = []
    sx = target_w / original_w
    sy = target_h / original_h
    image_area = float(original_w * original_h)
    for x, y, w, h in faces:
        if (w * h) / image_area < 0.035:
            continue
        pad_x = 0.18 * w
        pad_y = 0.18 * h
        boxes.append(
            (
                max(0.0, (x - pad_x) * sx),
                max(0.0, (y - pad_y) * sy),
                min(float(target_w), (x + w + pad_x) * sx),
                min(float(target_h), (y + h + pad_y) * sy),
            )
        )
    return boxes


def analyze_vanishing_point(image_path: Path, max_dim: int = 1536) -> VanishingPointAnalysis:
    try:
        import cv2
    except Exception as exc:
        raise RuntimeError("OpenCV is required for vanishing-point analysis.") from exc

    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise RuntimeError(f"Could not read image: {image_path}")
    original_h, original_w = image_bgr.shape[:2]
    diagram_scene, diagram_meta = detect_nonphotographic_diagram_scene(image_bgr)
    roi = detect_analysis_roi(image_bgr)
    roi_x1, roi_y1, roi_x2, roi_y2 = roi
    analysis_bgr = image_bgr[roi_y1:roi_y2, roi_x1:roi_x2]
    analysis_h, analysis_w = analysis_bgr.shape[:2]
    scale = min(1.0, max_dim / max(analysis_w, analysis_h))
    if scale < 1.0:
        resized = cv2.resize(analysis_bgr, (int(analysis_w * scale), int(analysis_h * scale)), interpolation=cv2.INTER_AREA)
    else:
        resized = analysis_bgr
    h, w = resized.shape[:2]
    guide_mask = colored_guide_mask(resized)
    has_colored_guides = has_colored_guide_overlay(resized, guide_mask=guide_mask)
    analysis_input = remove_colored_guide_overlay(resized, guide_mask) if has_colored_guides else resized
    gray = cv2.cvtColor(analysis_input, cv2.COLOR_BGR2GRAY)
    line_set = extract_room_structure_lines(analysis_input)
    scene_lines = line_set.lines
    display_lines = line_set.display_lines
    if has_colored_guides:
        scene_lines = filter_colored_guide_lines(scene_lines, resized)
        display_lines = filter_colored_guide_lines(display_lines, resized)
    if roi != (0, 0, original_w, original_h):
        scene_lines = filter_border_room_lines(scene_lines, w, h)
        display_lines = filter_border_room_lines(display_lines, w, h)
        display_lines = cap_screenshot_display_lines(display_lines, max_lines=6)
    light_shadow_lines = line_set.light_shadow_lines
    if has_colored_guides:
        light_shadow_lines = filter_colored_guide_lines(light_shadow_lines, resized)
    light_shadow_lines = filter_border_light_shadow_lines(light_shadow_lines, w, h, image_bgr=analysis_input, gray=gray)
    foreground_boxes = np.asarray(line_set.foreground_boxes, dtype=np.float32).reshape(-1, 4)
    natural_texture_scene, natural_texture_meta = detect_natural_horizontal_texture_scene(
        analysis_input,
        scene_lines,
        display_lines,
        light_shadow_lines,
        foreground_boxes,
    )
    if natural_texture_scene:
        scene_lines = np.zeros((0, 4), dtype=np.float32)
        display_lines = np.zeros((0, 4), dtype=np.float32)
        light_shadow_lines = np.zeros((0, 4), dtype=np.float32)
    if diagram_scene:
        scene_lines = np.zeros((0, 4), dtype=np.float32)
        display_lines = np.zeros((0, 4), dtype=np.float32)
        light_shadow_lines = np.zeros((0, 4), dtype=np.float32)
    lines = select_vanishing_point_estimation_lines(scene_lines, w, h)
    if roi != (0, 0, original_w, original_h):
        display_lines = cap_screenshot_display_lines(lines, max_lines=6)
    if (
        light_shadow_lines.shape[0] == 0
        and lines.shape[0] < 6
        and not natural_texture_scene
        and not has_colored_guides
    ):
        light_shadow_lines = select_high_confidence_context_light_lines(
            display_lines,
            analysis_input,
            gray,
            foreground_boxes,
        )
    soft_texture_scene, soft_texture_meta = detect_unstructured_soft_texture_closeup(
        lines,
        display_lines,
        light_shadow_lines,
        foreground_boxes,
        w,
        h,
    )
    foreground_texture_scene, foreground_texture_meta = detect_foreground_texture_line_scene(
        lines,
        display_lines,
        light_shadow_lines,
        foreground_boxes,
        w,
        h,
    )
    if soft_texture_scene or foreground_texture_scene:
        scene_lines = np.zeros((0, 4), dtype=np.float32)
        display_lines = np.zeros((0, 4), dtype=np.float32)
        light_shadow_lines = np.zeros((0, 4), dtype=np.float32)
        lines = np.zeros((0, 4), dtype=np.float32)
    diag = float(np.hypot(w, h))
    if lines.shape[0] < 6:
        vp = (float(w) / 2.0, float(h) / 2.0)
        inlier_mask = np.zeros(lines.shape[0], dtype=bool)
        display_inlier_mask = np.zeros(display_lines.shape[0], dtype=bool)
        weighted_inlier_ratio = 0.0
        intersections_used = 0
        median_error_fraction = 1.0
        inlier_ratio = 0.0
        fake_probability = 0.5
        lines = map_lines_to_original_image(lines, scale, roi_x1, roi_y1)
        display_lines = map_lines_to_original_image(display_lines, scale, roi_x1, roi_y1)
        light_shadow_lines = map_lines_to_original_image(light_shadow_lines, scale, roi_x1, roi_y1)
        light_shadow_lines = filter_supported_light_shadow_lines_on_original(light_shadow_lines, image_bgr)
        foreground_boxes = map_boxes_to_original_image(foreground_boxes, scale, roi_x1, roi_y1)
        vp = (float(vp[0] / scale + roi_x1), float(vp[1] / scale + roi_y1))
        extraction_meta = dict(line_set.meta)
        extraction_meta["display_lines"] = int(display_lines.shape[0])
        extraction_meta["light_shadow_lines"] = int(light_shadow_lines.shape[0])
        if has_colored_guides:
            extraction_meta["colored_guide_overlay_removed"] = True
        if natural_texture_scene:
            extraction_meta.update(natural_texture_meta)
            extraction_meta["natural_horizontal_texture_scene"] = True
        if diagram_scene:
            extraction_meta.update(diagram_meta)
            extraction_meta["nonphotographic_diagram_scene"] = True
        if soft_texture_scene:
            extraction_meta.update(soft_texture_meta)
            extraction_meta["unstructured_soft_texture_closeup"] = True
        if foreground_texture_scene:
            extraction_meta.update(foreground_texture_meta)
            extraction_meta["foreground_texture_line_scene"] = True
        if roi != (0, 0, original_w, original_h):
            extraction_meta["analysis_roi_xyxy"] = [int(roi_x1), int(roi_y1), int(roi_x2), int(roi_y2)]
        return VanishingPointAnalysis(
            image_size=(original_w, original_h),
            lines=lines.astype(np.float32),
            display_lines=display_lines.astype(np.float32),
            display_inlier_mask=display_inlier_mask,
            light_shadow_lines=light_shadow_lines.astype(np.float32),
            foreground_boxes=foreground_boxes.astype(np.float32),
            inlier_mask=inlier_mask,
            vanishing_point=(float(vp[0]), float(vp[1])),
            inlier_ratio=inlier_ratio,
            weighted_inlier_ratio=float(weighted_inlier_ratio),
            median_line_error_fraction=median_error_fraction,
            intersections_used=intersections_used,
            fake_probability=fake_probability,
            extraction_meta=extraction_meta,
        )

    vp, inlier_mask, weighted_inlier_ratio, intersections_used = estimate_dominant_vanishing_point(lines, w, h)
    if vp is None:
        vp = (float(w) / 2.0, float(h) / 2.0)
        inlier_mask = np.zeros(lines.shape[0], dtype=bool)
        display_inlier_mask = np.zeros(display_lines.shape[0], dtype=bool)
        weighted_inlier_ratio = 0.0
        intersections_used = 0
        median_error_fraction = 1.0
        inlier_ratio = 0.0
        fake_probability = 0.5
        lines = map_lines_to_original_image(lines, scale, roi_x1, roi_y1)
        display_lines = map_lines_to_original_image(display_lines, scale, roi_x1, roi_y1)
        light_shadow_lines = map_lines_to_original_image(light_shadow_lines, scale, roi_x1, roi_y1)
        light_shadow_lines = filter_supported_light_shadow_lines_on_original(light_shadow_lines, image_bgr)
        foreground_boxes = map_boxes_to_original_image(foreground_boxes, scale, roi_x1, roi_y1)
        vp = (float(vp[0] / scale + roi_x1), float(vp[1] / scale + roi_y1))
        extraction_meta = dict(line_set.meta)
        extraction_meta["display_lines"] = int(display_lines.shape[0])
        extraction_meta["light_shadow_lines"] = int(light_shadow_lines.shape[0])
        extraction_meta["unstable_vanishing_point_cluster"] = True
        if has_colored_guides:
            extraction_meta["colored_guide_overlay_removed"] = True
        if natural_texture_scene:
            extraction_meta.update(natural_texture_meta)
            extraction_meta["natural_horizontal_texture_scene"] = True
        if diagram_scene:
            extraction_meta.update(diagram_meta)
            extraction_meta["nonphotographic_diagram_scene"] = True
        if soft_texture_scene:
            extraction_meta.update(soft_texture_meta)
            extraction_meta["unstructured_soft_texture_closeup"] = True
        if foreground_texture_scene:
            extraction_meta.update(foreground_texture_meta)
            extraction_meta["foreground_texture_line_scene"] = True
        if roi != (0, 0, original_w, original_h):
            extraction_meta["analysis_roi_xyxy"] = [int(roi_x1), int(roi_y1), int(roi_x2), int(roi_y2)]
        return VanishingPointAnalysis(
            image_size=(original_w, original_h),
            lines=lines.astype(np.float32),
            display_lines=display_lines.astype(np.float32),
            display_inlier_mask=display_inlier_mask,
            light_shadow_lines=light_shadow_lines.astype(np.float32),
            foreground_boxes=foreground_boxes.astype(np.float32),
            inlier_mask=inlier_mask,
            vanishing_point=(float(vp[0]), float(vp[1])),
            inlier_ratio=inlier_ratio,
            weighted_inlier_ratio=float(weighted_inlier_ratio),
            median_line_error_fraction=median_error_fraction,
            intersections_used=intersections_used,
            fake_probability=fake_probability,
            extraction_meta=extraction_meta,
        )

    light_shadow_lines = filter_light_lines_near_vanishing_point(light_shadow_lines, vp, w, h, lines.shape[0])
    line_models = homogeneous_lines(lines)
    distances = point_line_distances(line_models, vp)
    if display_lines.shape[0]:
        display_distances = point_line_distances(homogeneous_lines(display_lines), vp)
        display_inlier_mask = display_distances <= max(14.0, 0.028 * diag)
    else:
        display_inlier_mask = np.zeros(0, dtype=bool)
    inlier_distances = distances[inlier_mask]
    median_error_fraction = float(np.median(inlier_distances) / diag) if inlier_distances.size else 1.0
    inlier_ratio = float(inlier_mask.mean())
    fake_probability = score_vanishing_point_risk(inlier_ratio, weighted_inlier_ratio, median_error_fraction)

    lines = map_lines_to_original_image(lines, scale, roi_x1, roi_y1)
    display_lines = map_lines_to_original_image(display_lines, scale, roi_x1, roi_y1)
    light_shadow_lines = map_lines_to_original_image(light_shadow_lines, scale, roi_x1, roi_y1)
    light_shadow_lines = filter_supported_light_shadow_lines_on_original(light_shadow_lines, image_bgr)
    foreground_boxes = map_boxes_to_original_image(foreground_boxes, scale, roi_x1, roi_y1)
    vp = (float(vp[0] / scale + roi_x1), float(vp[1] / scale + roi_y1))
    extraction_meta = dict(line_set.meta)
    extraction_meta["display_lines"] = int(display_lines.shape[0])
    extraction_meta["light_shadow_lines"] = int(light_shadow_lines.shape[0])
    if has_colored_guides:
        extraction_meta["colored_guide_overlay_removed"] = True
    if natural_texture_scene:
        extraction_meta.update(natural_texture_meta)
        extraction_meta["natural_horizontal_texture_scene"] = True
    if diagram_scene:
        extraction_meta.update(diagram_meta)
        extraction_meta["nonphotographic_diagram_scene"] = True
    if soft_texture_scene:
        extraction_meta.update(soft_texture_meta)
        extraction_meta["unstructured_soft_texture_closeup"] = True
    if foreground_texture_scene:
        extraction_meta.update(foreground_texture_meta)
        extraction_meta["foreground_texture_line_scene"] = True
    if roi != (0, 0, original_w, original_h):
        extraction_meta["analysis_roi_xyxy"] = [int(roi_x1), int(roi_y1), int(roi_x2), int(roi_y2)]

    return VanishingPointAnalysis(
        image_size=(original_w, original_h),
        lines=lines.astype(np.float32),
        display_lines=display_lines.astype(np.float32),
        display_inlier_mask=display_inlier_mask,
        light_shadow_lines=light_shadow_lines.astype(np.float32),
        foreground_boxes=foreground_boxes.astype(np.float32),
        inlier_mask=inlier_mask,
        vanishing_point=(float(vp[0]), float(vp[1])),
        inlier_ratio=inlier_ratio,
        weighted_inlier_ratio=float(weighted_inlier_ratio),
        median_line_error_fraction=median_error_fraction,
        intersections_used=intersections_used,
        fake_probability=fake_probability,
        extraction_meta=extraction_meta,
    )


def detect_natural_horizontal_texture_scene(
    image_bgr: np.ndarray,
    scene_lines: np.ndarray,
    display_lines: np.ndarray,
    light_shadow_lines: np.ndarray,
    foreground_boxes: np.ndarray | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Detect outdoor/natural bands that should not be presented as room geometry."""
    room_lines = np.asarray(scene_lines, dtype=np.float32).reshape(-1, 4)
    height, width = image_bgr.shape[:2]
    diag = float(np.hypot(width, height))
    display = np.asarray(display_lines, dtype=np.float32).reshape(-1, 4)
    display_shallow_ratio = 0.0
    display_vertical_count = 0
    display_long_shallow_count = 0
    display_very_long_shallow_count = 0
    display_long_vertical_count = 0
    if display.shape[0]:
        display_dx = display[:, 2] - display[:, 0]
        display_dy = display[:, 3] - display[:, 1]
        display_lengths = np.hypot(display_dx, display_dy)
        display_angles = np.abs(np.degrees(np.arctan2(display_dy, display_dx))) % 180.0
        display_horizontal_distance = np.minimum(display_angles, np.abs(display_angles - 180.0))
        display_shallow = display_horizontal_distance <= 25.0
        display_vertical = np.abs(display_angles - 90.0) <= 8.0
        display_shallow_ratio = float(np.mean(display_shallow))
        display_vertical_count = int(np.count_nonzero((np.abs(display_angles - 90.0) <= 8.0) & (display_lengths >= 0.08 * diag)))
        display_long_shallow_count = int(np.count_nonzero(display_shallow & (display_lengths >= 0.08 * diag)))
        display_very_long_shallow_count = int(np.count_nonzero((display_horizontal_distance <= 14.0) & (display_lengths >= 0.26 * diag)))
        display_long_vertical_count = int(np.count_nonzero(display_vertical & (display_lengths >= 0.12 * diag)))
    light = np.asarray(light_shadow_lines, dtype=np.float32).reshape(-1, 4)
    light_shallow_ratio = 0.0
    if light.shape[0]:
        light_dx = light[:, 2] - light[:, 0]
        light_dy = light[:, 3] - light[:, 1]
        light_angles = np.abs(np.degrees(np.arctan2(light_dy, light_dx))) % 180.0
        light_horizontal_distance = np.minimum(light_angles, np.abs(light_angles - 180.0))
        light_shallow_ratio = float(np.mean(light_horizontal_distance <= 25.0))
    if room_lines.shape[0] < 12:
        foreground = (
            np.asarray(foreground_boxes, dtype=np.float32).reshape(-1, 4)
            if foreground_boxes is not None and np.asarray(foreground_boxes).size
            else np.zeros((0, 4), dtype=np.float32)
        )
        has_foreground_occluder = bool(
            foreground.size
            and np.any((foreground[:, 2] - foreground[:, 0]) * (foreground[:, 3] - foreground[:, 1]) >= 0.18 * width * height)
        )
        clipped_upper_background_count = 0
        if has_foreground_occluder and display.shape[0]:
            foreground_list = [tuple(map(float, box)) for box in foreground.tolist()]
            expanded_foreground: list[tuple[float, float, float, float]] = []
            for x1, y1, x2, y2 in foreground_list:
                box_w = max(1.0, x2 - x1)
                box_h = max(1.0, y2 - y1)
                expanded_foreground.append(
                    (
                        max(0.0, x1 - 0.025 * box_w),
                        max(0.0, y1 - 0.025 * box_h),
                        min(float(width), x2 + 0.025 * box_w),
                        min(float(height), y2 + 0.025 * box_h),
                    )
                )
            centers = (display[:, :2] + display[:, 2:]) * 0.5
            for idx, line in enumerate(display):
                if centers[idx, 1] > 0.34 * height:
                    continue
                if display_horizontal_distance[idx] < 7.0:
                    continue
                if sample_foreground_fraction(line, foreground_list) > 0.05:
                    continue
                if line_touches_foreground_vertical_side(line, expanded_foreground, tolerance=max(12.0, 0.014 * diag)):
                    clipped_upper_background_count += 1
            if clipped_upper_background_count >= 3:
                return False, {}
        display_only_texture = (
            room_lines.shape[0] <= 12
            and display.shape[0] >= 6
            and (
                display_shallow_ratio >= 0.80
                or (
                    display_shallow_ratio >= 0.58
                    and display_long_shallow_count >= 3
                    and display_very_long_shallow_count >= 1
                    and display_long_vertical_count == 0
                )
            )
            and display_vertical_count <= 1
            and light.shape[0] == 0
        )
        if display_only_texture:
            return True, {
                "natural_texture_shallow_ratio": None,
                "natural_texture_display_shallow_ratio": round(float(display_shallow_ratio), 3),
                "natural_texture_light_shallow_ratio": round(float(light_shallow_ratio), 3),
                "natural_texture_long_shallow_lines": display_long_shallow_count,
                "natural_texture_very_long_shallow_lines": display_very_long_shallow_count,
                "natural_texture_steep_lines": 0,
                "natural_texture_vertical_lines": display_vertical_count,
            }
        return False, {}
    dx = room_lines[:, 2] - room_lines[:, 0]
    dy = room_lines[:, 3] - room_lines[:, 1]
    lengths = np.hypot(dx, dy)
    angles = np.abs(np.degrees(np.arctan2(dy, dx))) % 180.0
    horizontal_distance = np.minimum(angles, np.abs(angles - 180.0))
    shallow = horizontal_distance <= 25.0
    very_shallow = horizontal_distance <= 14.0
    vertical = np.abs(angles - 90.0) <= 8.0
    long = lengths >= 0.18 * diag
    very_long = lengths >= 0.32 * diag
    shallow_count = int(np.count_nonzero(shallow))
    long_shallow_count = int(np.count_nonzero(shallow & long))
    very_long_shallow_count = int(np.count_nonzero(very_shallow & very_long))
    steep_count = int(np.count_nonzero(~shallow))
    vertical_count = int(np.count_nonzero(vertical & long))
    shallow_ratio = shallow_count / max(1, room_lines.shape[0])

    horizontal_texture_like = (
        shallow_ratio >= 0.72
        and long_shallow_count >= 8
        and very_long_shallow_count >= 4
        and vertical_count <= 1
        and steep_count <= max(5, int(0.22 * room_lines.shape[0]))
        and display_shallow_ratio >= 0.55
    )
    if not horizontal_texture_like:
        return False, {}

    meta = {
        "natural_texture_shallow_ratio": round(float(shallow_ratio), 3),
        "natural_texture_display_shallow_ratio": round(float(display_shallow_ratio), 3),
        "natural_texture_light_shallow_ratio": round(float(light_shallow_ratio), 3),
        "natural_texture_long_shallow_lines": long_shallow_count,
        "natural_texture_very_long_shallow_lines": very_long_shallow_count,
        "natural_texture_steep_lines": steep_count,
        "natural_texture_vertical_lines": vertical_count,
    }
    return True, meta


def filter_supported_light_shadow_lines_on_original(
    light_shadow_lines: np.ndarray,
    image_bgr: np.ndarray,
    min_support: float = 0.42,
) -> np.ndarray:
    import cv2

    lines = np.asarray(light_shadow_lines, dtype=np.float32).reshape(-1, 4)
    if lines.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    kept: list[np.ndarray] = []
    for line in lines:
        _contrast, contrast_support = line_normal_contrast_stats(gray, line)
        if contrast_support < min_support:
            continue
        kept.append(line.astype(np.float32))
    if not kept:
        return np.zeros((0, 4), dtype=np.float32)
    return np.asarray(kept, dtype=np.float32)


def detect_unstructured_soft_texture_closeup(
    scene_lines: np.ndarray,
    display_lines: np.ndarray,
    light_shadow_lines: np.ndarray,
    foreground_boxes: np.ndarray,
    width: int,
    height: int,
) -> tuple[bool, dict[str, Any]]:
    """Suppress short local texture strokes in close-up fabric/hair-like views."""
    room = np.asarray(scene_lines, dtype=np.float32).reshape(-1, 4)
    display = np.asarray(display_lines, dtype=np.float32).reshape(-1, 4)
    light = np.asarray(light_shadow_lines, dtype=np.float32).reshape(-1, 4)
    if light.shape[0] > 0 or display.shape[0] == 0 or display.shape[0] > 3 or room.shape[0] > 3:
        return False, {}
    diag = float(np.hypot(width, height))
    lengths = np.hypot(display[:, 2] - display[:, 0], display[:, 3] - display[:, 1])
    max_length = float(lengths.max()) if lengths.size else 0.0
    long_count = int(np.count_nonzero(lengths >= 0.075 * diag))
    foreground = np.asarray(foreground_boxes, dtype=np.float32).reshape(-1, 4)
    has_large_foreground = bool(
        foreground.size
        and np.any((foreground[:, 2] - foreground[:, 0]) * (foreground[:, 3] - foreground[:, 1]) >= 0.45 * width * height)
    )
    if not has_large_foreground:
        return False, {}
    if long_count > 0 or max_length >= max(82.0, 0.075 * diag):
        return False, {}
    return True, {
        "soft_texture_display_lines": int(display.shape[0]),
        "soft_texture_scene_lines": int(room.shape[0]),
        "soft_texture_max_line_fraction": round(float(max_length / max(diag, 1.0)), 3),
    }


def line_touches_foreground_vertical_side(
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
            within_y = by1 - tolerance <= y <= by2 + tolerance
            if within_y and (abs(x - bx1) <= tolerance or abs(x - bx2) <= tolerance):
                return True
    return False


def detect_foreground_texture_line_scene(
    scene_lines: np.ndarray,
    display_lines: np.ndarray,
    light_shadow_lines: np.ndarray,
    foreground_boxes: np.ndarray,
    width: int,
    height: int,
) -> tuple[bool, dict[str, Any]]:
    """Suppress hard stripes/hair/knit lines on a dominant foreground object."""
    display = np.asarray(display_lines, dtype=np.float32).reshape(-1, 4)
    light = np.asarray(light_shadow_lines, dtype=np.float32).reshape(-1, 4)
    foreground = np.asarray(foreground_boxes, dtype=np.float32).reshape(-1, 4)
    if display.shape[0] < 4 or light.shape[0] > 0 or foreground.size == 0:
        return False, {}

    image_area = float(width * height)
    box_areas = (foreground[:, 2] - foreground[:, 0]) * (foreground[:, 3] - foreground[:, 1])
    largest_area = float(box_areas.max()) if box_areas.size else 0.0
    if largest_area < 0.48 * image_area:
        return False, {}

    diag = float(np.hypot(width, height))
    expanded_boxes: list[tuple[float, float, float, float]] = []
    for x1, y1, x2, y2 in foreground.tolist():
        box_w = max(1.0, float(x2 - x1))
        box_h = max(1.0, float(y2 - y1))
        expanded_boxes.append(
            (
                max(0.0, float(x1) - 0.06 * box_w),
                max(0.0, float(y1) - 0.12 * box_h),
                min(float(width), float(x2) + 0.06 * box_w),
                min(float(height), float(y2) + 0.06 * box_h),
            )
        )

    dx = display[:, 2] - display[:, 0]
    dy = display[:, 3] - display[:, 1]
    lengths = np.hypot(dx, dy)
    angles = np.abs(np.degrees(np.arctan2(dy, dx))) % 180.0
    centers = (display[:, :2] + display[:, 2:]) * 0.5
    shallow_ratio = float(np.mean(np.minimum(angles, np.abs(angles - 180.0)) <= 25.0))
    vertical = np.abs(angles - 90.0) <= 8.0
    vertical_ratio = float(np.mean(vertical))
    long_count = int(np.count_nonzero(lengths >= max(70.0, 0.065 * diag)))
    strong_side_vertical_count = int(
        np.count_nonzero(
            vertical
            & (lengths >= max(145.0, 0.22 * height))
            & ((centers[:, 0] <= 0.16 * width) | (centers[:, 0] >= 0.84 * width))
        )
    )
    if strong_side_vertical_count >= 2 and display.shape[0] <= 8:
        return False, {}
    foreground_list = [tuple(map(float, box)) for box in foreground.tolist()]
    clipped_upper_background_count = 0
    for idx, line in enumerate(display):
        if centers[idx, 1] > 0.34 * height:
            continue
        if min(angles[idx], abs(angles[idx] - 180.0)) < 7.0:
            continue
        if sample_foreground_fraction(line, foreground_list) > 0.05:
            continue
        if line_touches_foreground_vertical_side(line, expanded_boxes, tolerance=max(12.0, 0.014 * diag)):
            clipped_upper_background_count += 1
    if clipped_upper_background_count >= 3:
        return False, {}
    foreground_hits = 0
    border_hits = 0
    for line in display:
        if sample_foreground_fraction(line, expanded_boxes) >= 0.30:
            foreground_hits += 1
        elif line_touches_foreground_border(line, expanded_boxes, tolerance=max(14.0, 0.018 * diag)):
            border_hits += 1
    foreground_line_fraction = (foreground_hits + border_hits) / max(1, display.shape[0])

    texture_orientation_like = shallow_ratio >= 0.55 and vertical_ratio <= 0.45
    if long_count < 3 or foreground_line_fraction < 0.62 or not texture_orientation_like:
        return False, {}
    return True, {
        "foreground_texture_display_lines": int(display.shape[0]),
        "foreground_texture_scene_lines": int(np.asarray(scene_lines, dtype=np.float32).reshape(-1, 4).shape[0]),
        "foreground_texture_long_lines": long_count,
        "foreground_texture_line_fraction": round(float(foreground_line_fraction), 3),
        "foreground_texture_largest_box_fraction": round(float(largest_area / max(image_area, 1.0)), 3),
        "foreground_texture_shallow_ratio": round(float(shallow_ratio), 3),
        "foreground_texture_vertical_ratio": round(float(vertical_ratio), 3),
        "foreground_texture_strong_side_vertical_count": strong_side_vertical_count,
    }


def detect_nonphotographic_diagram_scene(image_bgr: np.ndarray) -> tuple[bool, dict[str, Any]]:
    """Detect flat infographic/slide inputs whose lines are not scene geometry."""
    try:
        import cv2
    except Exception:
        return False, {}
    height, width = image_bgr.shape[:2]
    if width <= 0 or height <= 0:
        return False, {}
    aspect = height / max(width, 1)
    # Tall social screenshots are handled by ROI cropping; this detector targets
    # slide-like diagrams with large flat grey/white backgrounds.
    if aspect < 0.70 or aspect > 1.45:
        return False, {}
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    saturation = hsv[:, :, 1].astype(np.float32)
    sat_p75 = float(np.percentile(saturation, 75))
    sat_mean = float(saturation.mean())
    edges = cv2.Canny(gray, 50, 150, L2gradient=True)
    edge_fraction = float(edges.mean() / 255.0)
    cell_stds: list[float] = []
    for y in range(0, max(0, height - 15), 16):
        for x in range(0, max(0, width - 15), 16):
            cell_stds.append(float(gray[y : y + 16, x : x + 16].std()))
    low_std_fraction = float(np.mean(np.asarray(cell_stds, dtype=np.float32) < 8.0)) if cell_stds else 0.0
    diagram_like = sat_p75 <= 8.0 and sat_mean <= 26.0 and low_std_fraction >= 0.72 and edge_fraction <= 0.045
    if not diagram_like:
        return False, {}
    return True, {
        "diagram_saturation_p75": round(sat_p75, 3),
        "diagram_saturation_mean": round(sat_mean, 3),
        "diagram_low_std_cell_fraction": round(low_std_fraction, 3),
        "diagram_edge_fraction": round(edge_fraction, 3),
    }


def select_high_confidence_context_light_lines(
    lines: np.ndarray,
    image_bgr: np.ndarray,
    gray: np.ndarray,
    foreground_boxes: np.ndarray,
    max_lines: int = 2,
) -> np.ndarray:
    """Promote obvious light/shadow boundaries when VP geometry is unavailable."""
    candidates = np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    if candidates.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    height, width = gray.shape
    diag = float(np.hypot(width, height))
    foreground = (
        [tuple(map(float, box)) for box in np.asarray(foreground_boxes, dtype=np.float32).reshape(-1, 4)]
        if np.asarray(foreground_boxes).size
        else []
    )
    scored: list[tuple[float, np.ndarray]] = []
    for line in candidates:
        x1, y1, x2, y2 = [float(v) for v in line]
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < max(95.0, 0.075 * diag):
            continue
        if sample_foreground_fraction(line, foreground) > 0.10:
            continue
        shadow_score = line_shadow_boundary_score(gray, line)
        luminance_delta, chroma_delta = line_luminance_chroma_delta(image_bgr, line)
        _contrast, contrast_support = line_normal_contrast_stats(gray, line)
        if shadow_score < 105.0 or luminance_delta < 82.0 or contrast_support < 0.52:
            continue
        if chroma_delta > max(46.0, luminance_delta * 0.48):
            continue
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        angle = abs(float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))) % 180.0
        near_horizontal = min(angle, abs(angle - 180.0)) <= 8.0
        if near_horizontal and cy <= 0.14 * height:
            continue
        background_zone = cy <= 0.72 * height or cx <= 0.22 * width or cx >= 0.76 * width
        if not background_zone:
            continue
        scored.append((length * (1.0 + min(1.5, shadow_score / 90.0)), line.astype(np.float32)))
    if not scored:
        return np.zeros((0, 4), dtype=np.float32)
    selected = sorted(scored, key=lambda item: item[0], reverse=True)[:max_lines]
    if len(selected) < max_lines:
        selected.extend(
            select_collinear_light_boundary_continuations(
                candidates,
                [line for _score, line in selected],
                image_bgr,
                gray,
                foreground,
                width,
                height,
                max_lines=max_lines - len(selected),
            )
        )
    return np.asarray([line for _score, line in selected], dtype=np.float32)


def select_collinear_light_boundary_continuations(
    candidates: np.ndarray,
    anchors: list[np.ndarray],
    image_bgr: np.ndarray,
    gray: np.ndarray,
    foreground: list[tuple[float, float, float, float]],
    width: int,
    height: int,
    max_lines: int,
) -> list[tuple[float, np.ndarray]]:
    if max_lines <= 0 or not anchors:
        return []
    diag = float(np.hypot(width, height))
    ranked: list[tuple[float, np.ndarray]] = []
    for line in np.asarray(candidates, dtype=np.float32).reshape(-1, 4):
        if any(np.linalg.norm(line.astype(np.float32) - anchor.astype(np.float32)) <= 3.0 for anchor in anchors):
            continue
        x1, y1, x2, y2 = [float(v) for v in line]
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < max(105.0, 0.085 * diag):
            continue
        if sample_foreground_fraction(line, foreground) > 0.10:
            continue
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        if not (cx <= 0.22 * width or cx >= 0.74 * width or cy <= 0.48 * height):
            continue
        shadow_score = line_shadow_boundary_score(gray, line)
        luminance_delta, chroma_delta = line_luminance_chroma_delta(image_bgr, line)
        _contrast, contrast_support = line_normal_contrast_stats(gray, line)
        if contrast_support < 0.42:
            continue
        if shadow_score < 10.0 and luminance_delta < 6.0 and contrast_support < 0.34:
            continue
        if chroma_delta > max(55.0, max(luminance_delta, 1.0) * 2.0):
            continue
        if not any(light_line_continues_anchor(line, anchor, width, height) for anchor in anchors):
            continue
        ranked.append((length * (1.0 + min(1.0, max(shadow_score, luminance_delta) / 70.0)), line.astype(np.float32)))
    return sorted(ranked, key=lambda item: item[0], reverse=True)[:max_lines]


def light_line_continues_anchor(line: np.ndarray, anchor: np.ndarray, width: int, height: int) -> bool:
    diag = float(np.hypot(width, height))
    direction = line_direction(line)
    anchor_direction = line_direction(anchor)
    angle_delta = abs(float(direction[0] * anchor_direction[1] - direction[1] * anchor_direction[0]))
    if angle_delta > np.sin(np.deg2rad(5.0)):
        return False
    normal = np.array([-anchor_direction[1], anchor_direction[0]], dtype=np.float32)
    anchor_point = anchor[:2].astype(np.float32)
    line_center = (line[:2].astype(np.float32) + line[2:].astype(np.float32)) * 0.5
    distance = abs(float((line_center - anchor_point) @ normal))
    if distance > max(48.0, 0.055 * diag):
        return False
    tangent = anchor_direction.astype(np.float32)
    anchor_proj = np.sort(np.asarray([float(anchor[:2] @ tangent), float(anchor[2:] @ tangent)], dtype=np.float32))
    line_proj = np.sort(np.asarray([float(line[:2] @ tangent), float(line[2:] @ tangent)], dtype=np.float32))
    gap = max(float(anchor_proj[0] - line_proj[1]), float(line_proj[0] - anchor_proj[1]), 0.0)
    return gap <= max(260.0, 0.22 * diag)


def detect_analysis_roi(image_bgr: np.ndarray) -> tuple[int, int, int, int]:
    """Crop social/app screenshots down to the actual photo when obvious.

    Many user inputs are phone screenshots with status bars, reply bars, text
    captions, or large white margins. Those UI regions contain straight edges
    that are not scene geometry. This conservative ROI detector only activates
    on tall screenshots and keeps the full image unless it finds one large,
    textured content band.
    """
    import cv2

    height, width = image_bgr.shape[:2]
    small_w = 360
    scale = min(1.0, small_w / max(width, 1))
    if scale < 1.0:
        small_bgr = cv2.resize(image_bgr, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    else:
        small_bgr = image_bgr
    small = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
    sh, sw = small.shape
    background_roi = detect_photo_roi_against_app_background(small_bgr, scale, width, height)
    if background_roi is not None:
        return background_roi
    framed_roi = detect_large_embedded_photo_frame(small_bgr, scale, width, height)
    if framed_roi is not None:
        if roi_has_app_or_web_shell(small_bgr, framed_roi, scale, width, height):
            return framed_roi
    if height / max(width, 1) < 1.25:
        return (0, 0, width, height)

    sobel_x = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.magnitude(sobel_x, sobel_y)
    row_activity = edge.mean(axis=1)
    local_mean = cv2.blur(small.astype(np.float32), (21, 21))
    local_variance = cv2.blur((small.astype(np.float32) - local_mean) ** 2, (21, 21))
    row_texture = np.sqrt(np.maximum(local_variance, 0.0)).mean(axis=1)
    activity = row_activity + 1.4 * row_texture
    smooth = cv2.blur(activity.reshape(-1, 1).astype(np.float32), (1, max(9, sh // 90))).reshape(-1)
    threshold = max(float(np.percentile(smooth, 58)), float(np.median(smooth) + 0.18 * np.std(smooth)))
    active = smooth >= threshold

    runs: list[tuple[int, int]] = []
    start: int | None = None
    for idx, value in enumerate(active.tolist() + [False]):
        if value and start is None:
            start = idx
        elif not value and start is not None:
            if idx - start >= max(40, int(0.16 * sh)):
                runs.append((start, idx))
            start = None
    if not runs:
        return (0, 0, width, height)

    center = sh * 0.5
    best = max(runs, key=lambda item: (item[1] - item[0]) - 0.15 * abs((item[0] + item[1]) * 0.5 - center))
    y1_small, y2_small = best
    if y2_small - y1_small < 0.25 * sh or y2_small - y1_small > 0.92 * sh:
        return (0, 0, width, height)

    band = small[y1_small:y2_small]
    col_edge = cv2.Sobel(band, cv2.CV_32F, 1, 0, ksize=3)
    col_activity = np.abs(col_edge).mean(axis=0) + 0.8 * band.std(axis=0)
    col_smooth = cv2.blur(col_activity.reshape(1, -1).astype(np.float32), (max(7, sw // 80), 1)).reshape(-1)
    col_threshold = max(float(np.percentile(col_smooth, 45)), float(np.median(col_smooth) + 0.10 * np.std(col_smooth)))
    col_active = col_smooth >= col_threshold
    x_runs: list[tuple[int, int]] = []
    start = None
    for idx, value in enumerate(col_active.tolist() + [False]):
        if value and start is None:
            start = idx
        elif not value and start is not None:
            if idx - start >= max(40, int(0.22 * sw)):
                x_runs.append((start, idx))
            start = None
    if x_runs:
        x1_small, x2_small = max(x_runs, key=lambda item: item[1] - item[0])
    else:
        x1_small, x2_small = 0, sw

    pad_y = max(3, int(0.012 * sh))
    pad_x = max(3, int(0.012 * sw))
    y1 = int(max(0, np.floor((y1_small - pad_y) / scale)))
    y2 = int(min(height, np.ceil((y2_small + pad_y) / scale)))
    x1 = int(max(0, np.floor((x1_small - pad_x) / scale)))
    x2 = int(min(width, np.ceil((x2_small + pad_x) / scale)))
    if (x2 - x1) < 0.45 * width or (y2 - y1) < 0.25 * height:
        return (0, 0, width, height)
    if x1 <= 0.03 * width and x2 >= 0.97 * width and y1 <= 0.07 * height and y2 >= 0.93 * height:
        return (0, 0, width, height)
    return (x1, y1, x2, y2)


def detect_photo_roi_against_app_background(
    small_bgr: np.ndarray,
    scale: float,
    original_width: int,
    original_height: int,
) -> tuple[int, int, int, int] | None:
    """Find a large embedded photo inside a tall app/social screenshot.

    The UI shell usually has a dominant border color (white/cream/black),
    while the actual photo differs from that background over a wide rectangle.
    This detector uses that border color and only accepts one large central
    content band, so ordinary full-frame portrait photos keep the full image.
    """
    import cv2

    sh, sw = small_bgr.shape[:2]
    if sh < 230 or sw < 180:
        return None

    lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB)
    border = max(8, int(0.045 * min(sw, sh)))
    border_pixels = np.concatenate(
        [
            lab[:border, :, :].reshape(-1, 3),
            lab[-border:, :, :].reshape(-1, 3),
            lab[:, :border, :].reshape(-1, 3),
            lab[:, -border:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    quantized = (border_pixels // 10).astype(np.int16)
    colors, counts = np.unique(quantized, axis=0, return_counts=True)
    background_lab = (colors[int(np.argmax(counts))].astype(np.float32) + 0.5) * 10.0

    color_distance = np.linalg.norm(lab.astype(np.float32) - background_lab.reshape(1, 1, 3), axis=2)
    gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.magnitude(sobel_x, sobel_y)
    edge_threshold = max(18.0, float(np.percentile(edge, 82)))
    content = (color_distance > 18.0) | (edge > edge_threshold)

    row_ratio = content.mean(axis=1).astype(np.float32)
    row_ratio = cv2.blur(row_ratio.reshape(-1, 1), (1, max(5, sh // 120))).reshape(-1)
    wide_roi = detect_wide_photo_band_roi(content, row_ratio, scale, original_width, original_height)
    if wide_roi is not None:
        if roi_has_app_or_web_shell(small_bgr, wide_roi, scale, original_width, original_height):
            return wide_roi

    row_active = row_ratio >= 0.22
    row_runs = boolean_runs(row_active, min_length=max(45, int(0.18 * sh)))
    if not row_runs:
        return None

    center = sh * 0.5
    candidate_runs: list[tuple[int, int, float]] = []
    for y1, y2 in row_runs:
        height_fraction = (y2 - y1) / sh
        if not (0.22 <= height_fraction <= 0.82):
            continue
        centrality_penalty = 0.10 * abs((y1 + y2) * 0.5 - center)
        score = float(row_ratio[y1:y2].mean() * (y2 - y1) - centrality_penalty)
        candidate_runs.append((y1, y2, score))
    if not candidate_runs:
        return None
    y1_small, y2_small, _score = max(candidate_runs, key=lambda item: item[2])

    band_content = content[y1_small:y2_small, :]
    col_ratio = band_content.mean(axis=0).astype(np.float32)
    col_ratio = cv2.blur(col_ratio.reshape(1, -1), (max(5, sw // 100), 1)).reshape(-1)
    col_active = col_ratio >= 0.18
    col_runs = boolean_runs(col_active, min_length=max(35, int(0.35 * sw)))
    if col_runs:
        x1_small, x2_small = max(col_runs, key=lambda item: (item[1] - item[0]) * float(col_ratio[item[0] : item[1]].mean()))
    else:
        strong_columns = np.where(col_ratio >= 0.14)[0]
        if strong_columns.size == 0:
            return None
        x1_small, x2_small = int(strong_columns[0]), int(strong_columns[-1]) + 1

    width_fraction = (x2_small - x1_small) / sw
    if width_fraction < 0.45:
        return None
    if x1_small <= 0.025 * sw and x2_small >= 0.975 * sw and y1_small <= 0.04 * sh and y2_small >= 0.96 * sh:
        return None

    pad_x = max(1, int(0.006 * sw))
    pad_y = max(1, int(0.006 * sh))
    x1 = int(max(0, np.floor((x1_small + pad_x) / scale)))
    y1 = int(max(0, np.floor((y1_small + pad_y) / scale)))
    x2 = int(min(original_width, np.ceil((x2_small - pad_x) / scale)))
    y2 = int(min(original_height, np.ceil((y2_small - pad_y) / scale)))
    if (x2 - x1) < 0.45 * original_width or (y2 - y1) < 0.22 * original_height:
        return None
    roi = (x1, y1, x2, y2)
    if not roi_has_app_or_web_shell(small_bgr, roi, scale, original_width, original_height):
        return None
    return roi


def detect_large_embedded_photo_frame(
    small_bgr: np.ndarray,
    scale: float,
    original_width: int,
    original_height: int,
) -> tuple[int, int, int, int] | None:
    """Find a large bordered photo/card inside a near-square web screenshot."""
    import cv2

    sh, sw = small_bgr.shape[:2]
    if sh < 260 or sw < 260:
        return None
    gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 55, 150, L2gradient=True)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), dtype="uint8"))
    hough = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=max(35, int(0.035 * min(sw, sh))),
        minLineLength=max(90, int(0.42 * min(sw, sh))),
        maxLineGap=max(8, int(0.012 * max(sw, sh))),
    )
    if hough is None:
        return None

    horizontals: list[tuple[float, float, float]] = []
    verticals: list[tuple[float, float, float]] = []
    for x1, y1, x2, y2 in np.asarray(hough, dtype=np.float32).reshape(-1, 4):
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length < max(90.0, 0.42 * min(sw, sh)):
            continue
        angle = abs(float(np.degrees(np.arctan2(dy, dx)))) % 180.0
        if min(angle, abs(angle - 180.0)) <= 3.0:
            horizontals.append((float((y1 + y2) * 0.5), float(min(x1, x2)), float(max(x1, x2))))
        elif abs(angle - 90.0) <= 3.0:
            verticals.append((float((x1 + x2) * 0.5), float(min(y1, y2)), float(max(y1, y2))))
    if len(horizontals) < 2 or len(verticals) < 2:
        return None

    candidates: list[tuple[float, float, float, float, float]] = []
    border_tol = max(5.0, 0.018 * max(sw, sh))
    for top_y, top_x1, top_x2 in horizontals:
        for bottom_y, bottom_x1, bottom_x2 in horizontals:
            if bottom_y <= top_y:
                continue
            box_h = bottom_y - top_y
            if not (0.42 * sh <= box_h <= 0.94 * sh):
                continue
            for left_x, left_y1, left_y2 in verticals:
                for right_x, right_y1, right_y2 in verticals:
                    if right_x <= left_x:
                        continue
                    box_w = right_x - left_x
                    if not (0.52 * sw <= box_w <= 0.96 * sw):
                        continue
                    if left_x <= 0.010 * sw and right_x >= 0.990 * sw and top_y <= 0.010 * sh and bottom_y >= 0.990 * sh:
                        continue
                    if top_y <= 0.010 * sh and bottom_y >= 0.990 * sh:
                        continue
                    if top_x1 > left_x + border_tol or top_x2 < right_x - border_tol:
                        continue
                    if bottom_x1 > left_x + border_tol or bottom_x2 < right_x - border_tol:
                        continue
                    if left_y1 > top_y + border_tol or left_y2 < bottom_y - border_tol:
                        continue
                    if right_y1 > top_y + border_tol or right_y2 < bottom_y - border_tol:
                        continue
                    margin_score = min(left_x, sw - right_x, top_y, sh - bottom_y)
                    outside_margin = max(left_x, sw - right_x, top_y, sh - bottom_y)
                    if margin_score < 2.0 and outside_margin < 0.055 * max(sw, sh):
                        continue
                    score = box_w * box_h + 0.08 * outside_margin * max(sw, sh)
                    candidates.append((left_x, top_y, right_x, bottom_y, score))
    if not candidates:
        return None
    left_x, top_y, right_x, bottom_y, _score = max(candidates, key=lambda item: item[4])
    pad = max(1.0, 0.004 * min(sw, sh))
    x1 = int(max(0, np.floor((left_x + pad) / scale)))
    y1 = int(max(0, np.floor((top_y + pad) / scale)))
    x2 = int(min(original_width, np.ceil((right_x - pad) / scale)))
    y2 = int(min(original_height, np.ceil((bottom_y - pad) / scale)))
    if (x2 - x1) < 0.50 * original_width or (y2 - y1) < 0.42 * original_height:
        return None
    if x1 <= 2 and y1 <= 2 and x2 >= original_width - 3 and y2 >= original_height - 3:
        return None
    return (x1, y1, x2, y2)


def roi_has_app_or_web_shell(
    small_bgr: np.ndarray,
    roi: tuple[int, int, int, int],
    scale: float,
    original_width: int,
    original_height: int,
) -> bool:
    """Accept ROI crops only when the image looks like a screenshot/web shell."""
    import cv2

    x1, y1, x2, y2 = roi
    if x2 <= x1 or y2 <= y1:
        return False
    width = float(max(original_width, 1))
    height = float(max(original_height, 1))
    roi_width_fraction = (x2 - x1) / width
    roi_height_fraction = (y2 - y1) / height
    aspect = height / width

    if aspect >= 1.25:
        return (
            roi_width_fraction >= 0.48
            and roi_height_fraction >= 0.18
            and y1 >= 0.045 * height
            and y2 <= 0.965 * height
        )

    # Near-square web/article screenshots need obvious light UI/page margins.
    if roi_width_fraction < 0.45 or roi_height_fraction < 0.18:
        return False
    if x1 < 0.035 * width or (width - x2) < 0.035 * width:
        return False
    if y1 < 0.070 * height or (height - y2) < 0.055 * height:
        return False

    sh, sw = small_bgr.shape[:2]
    sx1 = int(max(0, min(sw, round(x1 * scale))))
    sx2 = int(max(0, min(sw, round(x2 * scale))))
    sy1 = int(max(0, min(sh, round(y1 * scale))))
    sy2 = int(max(0, min(sh, round(y2 * scale))))
    if sx2 <= sx1 or sy2 <= sy1:
        return False

    outside_mask = np.ones((sh, sw), dtype=bool)
    outside_mask[sy1:sy2, sx1:sx2] = False
    if int(outside_mask.sum()) < max(200, int(0.08 * sh * sw)):
        return False

    hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
    outside_gray = gray[outside_mask]
    outside_sat = hsv[:, :, 1][outside_mask]
    light_low_sat = ((gray >= 225) & (hsv[:, :, 1] <= 45) & outside_mask).sum() / max(1, int(outside_mask.sum()))
    dark_low_sat = ((gray <= 58) & (hsv[:, :, 1] <= 55) & outside_mask).sum() / max(1, int(outside_mask.sum()))
    light_shell = (
        float(np.median(outside_gray)) >= 224.0
        and float(np.percentile(outside_sat, 75)) <= 55.0
        and float(light_low_sat) >= 0.52
    )
    dark_shell = (
        float(np.median(outside_gray)) <= 58.0
        and float(np.percentile(outside_sat, 75)) <= 65.0
        and float(dark_low_sat) >= 0.52
    )
    return light_shell or dark_shell


def detect_wide_photo_band_roi(
    content: np.ndarray,
    row_ratio: np.ndarray,
    scale: float,
    original_width: int,
    original_height: int,
) -> tuple[int, int, int, int] | None:
    """Prefer the wide embedded photo over captions, presenters, and reply bars."""
    sh, sw = content.shape[:2]
    wide_active = row_ratio >= 0.46
    runs = boolean_runs(wide_active, min_length=max(42, int(0.16 * sh)))
    if not runs:
        return None

    candidates: list[tuple[int, int, float]] = []
    for y1, y2 in runs:
        height_fraction = (y2 - y1) / sh
        if not (0.20 <= height_fraction <= 0.76):
            continue
        if y1 <= 0.06 * sh and y2 >= 0.94 * sh:
            continue
        # Prefer upper media blocks over presenter/caption areas below them.
        score = float(row_ratio[y1:y2].mean() * (y2 - y1) - 0.10 * y1)
        candidates.append((y1, y2, score))
    if not candidates:
        return None

    y1_small, y2_small, _score = max(candidates, key=lambda item: item[2])
    band_content = content[y1_small:y2_small]
    col_ratio = band_content.mean(axis=0).astype(np.float32)
    x_runs = boolean_runs(col_ratio >= 0.18, min_length=max(34, int(0.44 * sw)))
    if x_runs:
        x1_small, x2_small = max(x_runs, key=lambda item: (item[1] - item[0]) * float(col_ratio[item[0] : item[1]].mean()))
    else:
        strong_columns = np.where(col_ratio >= 0.12)[0]
        if strong_columns.size == 0:
            return None
        x1_small, x2_small = int(strong_columns[0]), int(strong_columns[-1]) + 1

    if (x2_small - x1_small) / sw < 0.45:
        return None
    pad_x = max(1, int(0.006 * sw))
    pad_y = max(1, int(0.006 * sh))
    x1 = int(max(0, np.floor((x1_small + pad_x) / scale)))
    y1 = int(max(0, np.floor((y1_small + pad_y) / scale)))
    x2 = int(min(original_width, np.ceil((x2_small - pad_x) / scale)))
    y2 = int(min(original_height, np.ceil((y2_small - pad_y) / scale)))
    if (x2 - x1) < 0.45 * original_width or (y2 - y1) < 0.18 * original_height:
        return None
    if x1 <= 0.025 * original_width and x2 >= 0.975 * original_width and y1 <= 0.04 * original_height and y2 >= 0.96 * original_height:
        return None
    return (x1, y1, x2, y2)


def boolean_runs(mask: np.ndarray, min_length: int) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for idx, value in enumerate(mask.astype(bool).tolist() + [False]):
        if value and start is None:
            start = idx
        elif not value and start is not None:
            if idx - start >= min_length:
                runs.append((start, idx))
            start = None
    return runs


def map_lines_to_original_image(lines: np.ndarray, scale: float, offset_x: int, offset_y: int) -> np.ndarray:
    if lines.size == 0:
        return lines.astype(np.float32).reshape(0, 4)
    mapped = np.asarray(lines, dtype=np.float32).reshape(-1, 4) / float(scale)
    mapped[:, [0, 2]] += float(offset_x)
    mapped[:, [1, 3]] += float(offset_y)
    return mapped.astype(np.float32)


def colored_guide_mask(image_bgr: np.ndarray) -> np.ndarray:
    try:
        import cv2
    except Exception:
        return np.zeros(image_bgr.shape[:2], dtype="uint8")
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    return (
        (
            (hue >= 78) & (hue <= 135) & (saturation >= 58) & (value >= 45)
        ).astype("uint8")
        * 255
    )


def has_colored_guide_overlay(image_bgr: np.ndarray, guide_mask: np.ndarray | None = None) -> bool:
    """Detect screenshots/images that already contain drawn guide-line overlays."""
    try:
        import cv2
    except Exception:
        return False
    height, width = image_bgr.shape[:2]
    if guide_mask is None:
        guide_mask = colored_guide_mask(image_bgr)
    if float(guide_mask.mean() / 255.0) < 0.0015:
        return False
    lines = detect_colored_guide_lines(image_bgr, guide_mask=guide_mask)
    if lines.size == 0:
        return False
    lengths = np.linalg.norm(lines[:, :2] - lines[:, 2:], axis=1)
    dx = lines[:, 2] - lines[:, 0]
    dy = lines[:, 3] - lines[:, 1]
    angles = np.abs(np.degrees(np.arctan2(dy, dx))) % 180.0
    axis_distance = np.minimum.reduce([angles, np.abs(angles - 90.0), np.abs(angles - 180.0)])
    long_oblique = (lengths >= max(90.0, 0.12 * min(width, height))) & (axis_distance >= 8.0)
    min_x = np.minimum(lines[:, 0], lines[:, 2])
    max_x = np.maximum(lines[:, 0], lines[:, 2])
    min_y = np.minimum(lines[:, 1], lines[:, 3])
    max_y = np.maximum(lines[:, 1], lines[:, 3])
    edge_touch = (
        (min_x <= 0.04 * width)
        | (max_x >= 0.96 * width)
        | (min_y <= 0.04 * height)
        | (max_y >= 0.96 * height)
    )
    return int(np.count_nonzero(long_oblique & edge_touch)) >= 2


def detect_colored_guide_lines(image_bgr: np.ndarray, guide_mask: np.ndarray | None = None) -> np.ndarray:
    try:
        import cv2
    except Exception:
        return np.zeros((0, 4), dtype=np.float32)
    height, width = image_bgr.shape[:2]
    if guide_mask is None:
        guide_mask = colored_guide_mask(image_bgr)
    if guide_mask.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    mask = cv2.morphologyEx(guide_mask, cv2.MORPH_CLOSE, np.ones((5, 5), dtype="uint8"))
    hough = cv2.HoughLinesP(
        mask,
        rho=1,
        theta=np.pi / 180,
        threshold=max(20, int(0.016 * min(width, height))),
        minLineLength=max(55, int(0.075 * min(width, height))),
        maxLineGap=max(18, int(0.025 * max(width, height))),
    )
    if hough is None:
        return np.zeros((0, 4), dtype=np.float32)
    return np.asarray(hough, dtype=np.float32).reshape(-1, 4)


def remove_colored_guide_overlay(image_bgr: np.ndarray, guide_mask: np.ndarray) -> np.ndarray:
    try:
        import cv2
    except Exception:
        return image_bgr
    if guide_mask.size == 0 or guide_mask.mean() <= 0:
        return image_bgr
    mask = cv2.dilate(guide_mask, np.ones((5, 5), dtype="uint8"), iterations=1)
    return cv2.inpaint(image_bgr, mask, 3, cv2.INPAINT_TELEA)


def filter_colored_guide_lines(lines: np.ndarray, image_bgr: np.ndarray) -> np.ndarray:
    room_lines = np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    if room_lines.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    guide_lines = detect_colored_guide_lines(image_bgr)
    height, width = image_bgr.shape[:2]
    kept = [
        line
        for line in room_lines
        if not (
            is_blue_cyan_annotation_line(image_bgr, line, min_hit_fraction=0.10)
            or colored_guide_line_support(image_bgr, line) >= 0.10
            or line_near_colored_guide(line, guide_lines, width, height)
        )
    ]
    if not kept:
        return np.zeros((0, 4), dtype=np.float32)
    return np.asarray(kept, dtype=np.float32)


def line_near_colored_guide(line: np.ndarray, guide_lines: np.ndarray, width: int, height: int) -> bool:
    if guide_lines.size == 0:
        return False
    diag = float(np.hypot(width, height))
    line_arr = np.asarray(line, dtype=np.float32).reshape(4)
    direction = line_direction(line_arr)
    normal = np.asarray([-direction[1], direction[0]], dtype=np.float32)
    p = line_arr[:2].astype(np.float32)
    length = float(np.linalg.norm(line_arr[2:] - line_arr[:2]))
    if length < max(40.0, 0.035 * diag):
        return False
    axis = direction
    line_min = min(float(line_arr[:2] @ axis), float(line_arr[2:] @ axis))
    line_max = max(float(line_arr[:2] @ axis), float(line_arr[2:] @ axis))
    for guide in np.asarray(guide_lines, dtype=np.float32).reshape(-1, 4):
        guide_length = float(np.linalg.norm(guide[2:] - guide[:2]))
        if guide_length < max(45.0, 0.040 * diag):
            continue
        guide_direction = line_direction(guide)
        angle_delta = abs(float(direction[0] * guide_direction[1] - direction[1] * guide_direction[0]))
        if angle_delta > np.sin(np.deg2rad(5.0)):
            continue
        distance = abs(float((guide[:2].astype(np.float32) - p) @ normal))
        if distance > max(12.0, 0.012 * diag):
            continue
        guide_min = min(float(guide[:2] @ axis), float(guide[2:] @ axis))
        guide_max = max(float(guide[:2] @ axis), float(guide[2:] @ axis))
        overlap = min(line_max, guide_max) - max(line_min, guide_min)
        if overlap >= max(36.0, 0.16 * min(length, guide_length)):
            return True
    return False


def colored_guide_line_support(image_bgr: np.ndarray, line: np.ndarray) -> float:
    """Fraction of a line supported by saturated blue/cyan/orange overlay pixels."""
    try:
        import cv2
    except Exception:
        return 0.0
    height, width = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    x1, y1, x2, y2 = [float(v) for v in line]
    dx = x2 - x1
    dy = y2 - y1
    norm = float(np.hypot(dx, dy))
    if norm < 1e-6:
        return 0.0
    hits = 0
    valid = 0
    thin_fractions: list[float] = []
    radius = 5
    for t in np.linspace(0.06, 0.94, 19):
        px = int(round(x1 + dx * float(t)))
        py = int(round(y1 + dy * float(t)))
        if not (0 <= px < width and 0 <= py < height):
            continue
        valid += 1
        patch = hsv[max(0, py - radius) : min(height, py + radius + 1), max(0, px - radius) : min(width, px + radius + 1)]
        values = patch.reshape(-1, 3).astype(np.float32)
        hue = values[:, 0]
        saturation = values[:, 1]
        value = values[:, 2]
        guide = (
            (hue >= 78.0) & (hue <= 135.0) & (saturation >= 58.0) & (value >= 45.0)
        )
        if guide.any():
            fraction = float(guide.mean())
            if fraction <= 0.42:
                hits += 1
                thin_fractions.append(fraction)
    if valid < 6 or not thin_fractions:
        return 0.0
    if float(np.median(np.asarray(thin_fractions, dtype=np.float32))) > 0.36:
        return 0.0
    return hits / valid


def filter_border_light_shadow_lines(
    lines: np.ndarray,
    width: int,
    height: int,
    image_bgr: np.ndarray | None = None,
    gray: np.ndarray | None = None,
) -> np.ndarray:
    """Remove frame/photo-border edges from the light-shadow explanation."""
    light_lines = np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    if light_lines.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    centers = (light_lines[:, :2] + light_lines[:, 2:]) * 0.5
    dx = light_lines[:, 2] - light_lines[:, 0]
    dy = light_lines[:, 3] - light_lines[:, 1]
    lengths = np.hypot(dx, dy)
    angles = np.abs(np.degrees(np.arctan2(dy, dx))) % 180.0
    axis_distance = np.minimum.reduce([angles, np.abs(angles - 90.0), np.abs(angles - 180.0)])
    horizontal = np.minimum(angles, np.abs(angles - 180.0)) <= 5.0
    vertical = np.abs(angles - 90.0) <= 5.0
    near_top_bottom = (centers[:, 1] <= 0.045 * height) | (centers[:, 1] >= 0.955 * height)
    near_left_right = (centers[:, 0] <= 0.045 * width) | (centers[:, 0] >= 0.955 * width)
    near_wide_side = (centers[:, 0] <= 0.080 * width) | (centers[:, 0] >= 0.920 * width)
    side_edge_fragment = near_wide_side & (axis_distance <= 14.0) & (lengths <= 0.13 * float(np.hypot(width, height)))
    frame_edge = (horizontal & near_top_bottom & (lengths >= 0.28 * width)) | (
        vertical & near_left_right & (lengths >= 0.34 * height)
    ) | side_edge_fragment
    if image_bgr is not None and gray is not None and frame_edge.any():
        keep_as_light = np.zeros(light_lines.shape[0], dtype=bool)
        diag = float(np.hypot(width, height))
        for idx in np.where(frame_edge)[0]:
            line = light_lines[idx]
            cx, cy = [float(v) for v in centers[idx]]
            if cy <= 0.055 * height or cy >= 0.900 * height:
                continue
            if lengths[idx] < max(115.0, 0.085 * diag):
                continue
            if vertical[idx]:
                continue
            if not (cx <= 0.115 * width or cx >= 0.885 * width):
                continue
            shadow_score = line_shadow_boundary_score(gray, line)
            luminance_delta, chroma_delta = line_luminance_chroma_delta(image_bgr, line)
            _contrast, contrast_support = line_normal_contrast_stats(gray, line)
            if (
                shadow_score >= 76.0
                and luminance_delta >= 58.0
                and chroma_delta <= max(34.0, luminance_delta * 0.45)
                and contrast_support >= 0.55
            ):
                keep_as_light[idx] = True
        frame_edge = frame_edge & ~keep_as_light
    return light_lines[~frame_edge].astype(np.float32)


def filter_light_lines_near_vanishing_point(
    lines: np.ndarray,
    vanishing_point: tuple[float, float],
    width: int,
    height: int,
    structural_line_count: int,
) -> np.ndarray:
    """Do not treat perspective lines through the VP as light/shadow cues."""
    light_lines = np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    if light_lines.size == 0 or structural_line_count < 6:
        return light_lines.astype(np.float32)
    dx = light_lines[:, 2] - light_lines[:, 0]
    dy = light_lines[:, 3] - light_lines[:, 1]
    angles = np.abs(np.degrees(np.arctan2(dy, dx))) % 180.0
    axis_distance = np.minimum.reduce([angles, np.abs(angles - 90.0), np.abs(angles - 180.0)])
    centers = (light_lines[:, :2] + light_lines[:, 2:]) * 0.5
    distances = point_line_distances(homogeneous_lines(light_lines), vanishing_point)
    diag = float(np.hypot(width, height))
    threshold = max(18.0, 0.035 * diag)
    vp = np.asarray(vanishing_point, dtype=np.float32).reshape(1, 2)
    endpoint_distances = np.minimum(
        np.linalg.norm(light_lines[:, :2] - vp, axis=1),
        np.linalg.norm(light_lines[:, 2:] - vp, axis=1),
    )
    segment_endpoint_near_vp = endpoint_distances <= max(70.0, 0.11 * diag)
    upper_scene = centers[:, 1] <= 0.62 * height
    perspective_light = (axis_distance > 8.0) & (upper_scene | segment_endpoint_near_vp) & (distances <= threshold)
    return light_lines[~perspective_light].astype(np.float32)


def filter_border_room_lines(lines: np.ndarray, width: int, height: int) -> np.ndarray:
    """Remove embedded-photo frame edges from structural room lines."""
    room_lines = np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    if room_lines.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    centers = (room_lines[:, :2] + room_lines[:, 2:]) * 0.5
    dx = room_lines[:, 2] - room_lines[:, 0]
    dy = room_lines[:, 3] - room_lines[:, 1]
    lengths = np.hypot(dx, dy)
    angles = np.abs(np.degrees(np.arctan2(dy, dx))) % 180.0
    horizontal = np.minimum(angles, np.abs(angles - 180.0)) <= 4.0
    vertical = np.abs(angles - 90.0) <= 4.0
    near_top_bottom = (centers[:, 1] <= 0.105 * height) | (centers[:, 1] >= 0.950 * height)
    near_left_right = (centers[:, 0] <= 0.075 * width) | (centers[:, 0] >= 0.925 * width)
    frame_edge = (horizontal & near_top_bottom & (lengths >= 0.28 * width)) | (
        vertical & near_left_right & (lengths >= 0.30 * height)
    )
    return room_lines[~frame_edge].astype(np.float32)


def cap_screenshot_display_lines(lines: np.ndarray, max_lines: int = 8) -> np.ndarray:
    room_lines = np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    if room_lines.shape[0] <= max_lines:
        return room_lines.astype(np.float32)
    dx = room_lines[:, 2] - room_lines[:, 0]
    dy = room_lines[:, 3] - room_lines[:, 1]
    lengths = np.hypot(dx, dy)
    angles = np.abs(np.degrees(np.arctan2(dy, dx))) % 180.0
    horizontal = np.minimum(angles, np.abs(angles - 180.0)) <= 7.0
    vertical = np.abs(angles - 90.0) <= 8.0
    oblique = ~(horizontal | vertical)
    if int(oblique.sum()) >= min(4, max_lines):
        selected: list[int] = []
        for indices, limit in (
            (np.where(oblique & (angles < 90.0))[0], max(1, max_lines // 2)),
            (np.where(oblique & (angles >= 90.0))[0], max(1, max_lines - max_lines // 2)),
        ):
            if indices.size == 0:
                continue
            order = indices[np.argsort(-lengths[indices])[:limit]]
            selected.extend(int(idx) for idx in order)
        if len(selected) < max_lines:
            for idx in np.where(oblique)[0][np.argsort(-lengths[oblique])]:
                item = int(idx)
                if item not in selected:
                    selected.append(item)
                if len(selected) >= max_lines:
                    break
        selected = sorted(set(selected), key=lambda idx: -float(lengths[idx]))[:max_lines]
        return room_lines[selected].astype(np.float32)
    groups = [
        (np.where(oblique & (angles < 90.0))[0], 3),
        (np.where(oblique & (angles >= 90.0))[0], 3),
        (np.where(horizontal)[0], 1),
        (np.where(vertical)[0], 1),
    ]
    selected: list[int] = []
    for indices, limit in groups:
        if indices.size == 0:
            continue
        order = indices[np.argsort(-lengths[indices])[:limit]]
        selected.extend(int(idx) for idx in order)
        if len(selected) >= max_lines:
            break
    if len(selected) < max_lines:
        for idx in np.argsort(-lengths):
            item = int(idx)
            if item not in selected:
                selected.append(item)
            if len(selected) >= max_lines:
                break
    selected = sorted(set(selected), key=lambda idx: -float(lengths[idx]))[:max_lines]
    return room_lines[selected].astype(np.float32)


def map_boxes_to_original_image(boxes: np.ndarray, scale: float, offset_x: int, offset_y: int) -> np.ndarray:
    if boxes.size == 0:
        return boxes.astype(np.float32).reshape(0, 4)
    mapped = np.asarray(boxes, dtype=np.float32).reshape(-1, 4) / float(scale)
    mapped[:, [0, 2]] += float(offset_x)
    mapped[:, [1, 3]] += float(offset_y)
    return mapped.astype(np.float32)


def select_structural_lines(raw_lines: np.ndarray, width: int, height: int, max_lines: int = 120) -> np.ndarray:
    lines = np.asarray(raw_lines, dtype=np.float32).reshape(-1, 4)
    if lines.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    finite = np.isfinite(lines).all(axis=1)
    lines = lines[finite]
    if lines.size == 0:
        return np.zeros((0, 4), dtype=np.float32)

    lengths = np.linalg.norm(lines[:, :2] - lines[:, 2:], axis=1)
    diag = float(np.hypot(width, height))
    min_length = max(22.0, 0.018 * diag)
    long_mask = lengths >= min_length
    lines = lines[long_mask]
    lengths = lengths[long_mask]
    if lines.size == 0:
        return np.zeros((0, 4), dtype=np.float32)

    dx = lines[:, 2] - lines[:, 0]
    dy = lines[:, 3] - lines[:, 1]
    angles = np.abs(np.degrees(np.arctan2(dy, dx))) % 180.0
    centers = (lines[:, :2] + lines[:, 2:]) / 2.0
    top_or_sides = (centers[:, 1] <= 0.62 * height) | (centers[:, 0] <= 0.18 * width) | (centers[:, 0] >= 0.82 * width)
    vertical_background = (
        (np.abs(angles - 90.0) <= 8.0)
        & ((centers[:, 0] <= 0.28 * width) | (centers[:, 0] >= 0.72 * width) | (centers[:, 1] <= 0.58 * height))
    )
    axis_distance = np.minimum.reduce([angles, np.abs(angles - 90.0), np.abs(angles - 180.0)])
    perspective_like = ((axis_distance >= 5.0) & top_or_sides) | vertical_background
    lines = lines[perspective_like]
    lengths = lengths[perspective_like]
    if lines.size == 0:
        return np.zeros((0, 4), dtype=np.float32)

    order = np.argsort(-lengths)
    return lines[order[:max_lines]].astype(np.float32)


def select_vanishing_point_estimation_lines(lines: np.ndarray, width: int, height: int) -> np.ndarray:
    """Use depth-direction lines for VP fitting, not door/window verticals.

    Vertical and horizontal architectural edges are useful to show the user
    what was detected, but a single-point perspective check should be driven
    by long oblique lines that plausibly recede into the scene.
    """
    if lines.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    all_lines = np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    diag = float(np.hypot(width, height))
    dx = all_lines[:, 2] - all_lines[:, 0]
    dy = all_lines[:, 3] - all_lines[:, 1]
    lengths = np.hypot(dx, dy)
    angles = np.abs(np.degrees(np.arctan2(dy, dx))) % 180.0
    axis_distance = np.minimum.reduce([angles, np.abs(angles - 90.0), np.abs(angles - 180.0)])
    centers = (all_lines[:, :2] + all_lines[:, 2:]) * 0.5
    long_enough = lengths >= max(55.0, 0.055 * diag)
    oblique_depth = axis_distance >= 8.0
    scene_zone = (
        (centers[:, 1] <= 0.74 * height)
        | (centers[:, 0] <= 0.20 * width)
        | (centers[:, 0] >= 0.80 * width)
    )
    selected = all_lines[long_enough & oblique_depth & scene_zone]
    if selected.shape[0]:
        selected_lengths = np.hypot(selected[:, 2] - selected[:, 0], selected[:, 3] - selected[:, 1])
        return selected[np.argsort(-selected_lengths)].astype(np.float32)
    return np.zeros((0, 4), dtype=np.float32)


def estimate_dominant_vanishing_point(
    lines: np.ndarray,
    width: int,
    height: int,
) -> tuple[tuple[float, float] | None, np.ndarray, float, int]:
    line_models = homogeneous_lines(lines)
    lengths = np.linalg.norm(lines[:, :2] - lines[:, 2:], axis=1)
    directions = lines[:, 2:] - lines[:, :2]
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    directions = np.divide(directions, norms, out=np.zeros_like(directions), where=norms > 0)

    candidates: list[tuple[float, float, float]] = []
    n = lines.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            angle_weight = abs(float(directions[i, 0] * directions[j, 1] - directions[i, 1] * directions[j, 0]))
            if angle_weight < 0.16:
                continue
            intersection = np.cross(line_models[i], line_models[j])
            if abs(intersection[2]) < 1e-6:
                continue
            x = float(intersection[0] / intersection[2])
            y = float(intersection[1] / intersection[2])
            if not (-width <= x <= 2 * width and -height <= y <= 2 * height):
                continue
            candidates.append((x, y, float(np.sqrt(lengths[i] * lengths[j]) * angle_weight)))

    if len(candidates) < 8:
        return None, np.zeros(n, dtype=bool), 0.0, len(candidates)

    candidates = sorted(candidates, key=lambda item: item[2], reverse=True)[:600]
    diag = float(np.hypot(width, height))
    threshold = max(14.0, 0.028 * diag)
    weights = np.maximum(lengths, 1.0)
    total_weight = float(weights.sum())

    best_point = None
    best_mask = np.zeros(n, dtype=bool)
    best_score = -1.0
    best_error = float("inf")
    for x, y, _weight in candidates:
        distances = point_line_distances(line_models, (x, y))
        mask = distances <= threshold
        weighted_ratio = float(weights[mask].sum() / total_weight)
        median_error = float(np.median(distances[mask])) if mask.any() else float("inf")
        score = weighted_ratio - 0.15 * min(median_error / threshold, 2.0)
        if score > best_score:
            best_point = (x, y)
            best_mask = mask
            best_score = score
            best_error = median_error

    weighted_inlier_ratio = float(weights[best_mask].sum() / total_weight)
    return best_point, best_mask, weighted_inlier_ratio, len(candidates)


def score_vanishing_point_risk(
    inlier_ratio: float,
    weighted_inlier_ratio: float,
    median_error_fraction: float,
) -> float:
    coherence = 0.7 * weighted_inlier_ratio + 0.3 * inlier_ratio
    # This is a strict single-vanishing-point diagnostic. A corridor-like
    # scene should put almost all long structural lines through one compact
    # cluster; a merely "best available" cluster is not enough.
    if weighted_inlier_ratio >= 0.88 and inlier_ratio >= 0.82 and median_error_fraction <= 0.012:
        return 0.15
    if weighted_inlier_ratio >= 0.80 and inlier_ratio >= 0.74 and median_error_fraction <= 0.018:
        return 0.62
    if weighted_inlier_ratio >= 0.70 and inlier_ratio >= 0.60 and median_error_fraction <= 0.03:
        return 0.74
    if weighted_inlier_ratio >= 0.60 and weighted_inlier_ratio < 0.80 and median_error_fraction <= 0.04:
        return 0.72
    if weighted_inlier_ratio >= 0.50 and inlier_ratio < 0.60 and median_error_fraction <= 0.025:
        return 0.68
    if coherence <= 0.35 or median_error_fraction >= 0.07:
        return 0.84
    if weighted_inlier_ratio <= 0.62 and inlier_ratio <= 0.50 and median_error_fraction <= 0.035:
        return 0.72
    risk = 1.0 - coherence
    if median_error_fraction > 0.04:
        risk += min(0.2, (median_error_fraction - 0.04) * 4.0)
    return float(np.clip(risk, 0.42, 0.84))


def homogeneous_lines(lines: np.ndarray) -> np.ndarray:
    p1 = np.concatenate([lines[:, 0:2], np.ones((lines.shape[0], 1), dtype=np.float32)], axis=1)
    p2 = np.concatenate([lines[:, 2:4], np.ones((lines.shape[0], 1), dtype=np.float32)], axis=1)
    models = np.cross(p1, p2)
    norms = np.linalg.norm(models[:, :2], axis=1, keepdims=True)
    return np.divide(models, norms, out=np.zeros_like(models), where=norms > 0)


def point_line_distances(line_models: np.ndarray, point: tuple[float, float]) -> np.ndarray:
    x, y = point
    return np.abs(line_models[:, 0] * x + line_models[:, 1] * y + line_models[:, 2])
