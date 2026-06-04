#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from geo_forensics.modules.vanishing_point import (
    analyze_vanishing_point,
    line_spatial_coverage_fraction,
    predict_vanishing_point,
    select_physical_geometry_evidence,
)
from geo_forensics.visualization.physical_geometry_overlay import save_physical_geometry_overlay


def main() -> int:
    parser = argparse.ArgumentParser(description="Check physical-geometry line selection against stress images.")
    parser.add_argument("--manifest", type=Path, default=Path("samples/geometry_stress/manifest.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/geometry_stress_quality"))
    parser.add_argument("--max-forbidden-fraction", type=float, default=0.20)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    contact_sheet_items: list[tuple[str, Path]] = []
    for case in manifest["cases"]:
        image_path = Path(case["image"])
        image = cv2.imread(str(image_path))
        if image is None:
            failures.append(f"{case['name']}: cannot read {image_path}")
            continue
        analysis = analyze_vanishing_point(image_path)
        evidence = select_physical_geometry_evidence(analysis, image_path=image_path)
        has_structural_geometry = evidence.has_structural_geometry
        expects_pre_annotated = bool(case.get("expect_pre_annotated"))
        expects_natural_texture = bool(case.get("expect_natural_texture"))
        expects_diagram_scene = bool(case.get("expect_diagram_scene"))
        expects_foreground_texture = bool(case.get("expect_foreground_texture"))
        if expects_pre_annotated:
            result = predict_vanishing_point(image_path, output_dir=args.output_dir / f"{case['name']}_predict")
            if result.status != "pre_annotated_image":
                failures.append(f"{case['name']}: expected pre_annotated_image, got {result.status}")
            has_structural_geometry = False
        if expects_natural_texture:
            if not analysis.extraction_meta.get("natural_horizontal_texture_scene"):
                failures.append(f"{case['name']}: expected natural_horizontal_texture_scene")
            result = predict_vanishing_point(image_path, output_dir=args.output_dir / f"{case['name']}_predict")
            if result.status != "insufficient_structural_geometry":
                failures.append(f"{case['name']}: expected insufficient_structural_geometry, got {result.status}")
            has_structural_geometry = False
        if expects_diagram_scene:
            if not analysis.extraction_meta.get("nonphotographic_diagram_scene"):
                failures.append(f"{case['name']}: expected nonphotographic_diagram_scene")
            result = predict_vanishing_point(image_path, output_dir=args.output_dir / f"{case['name']}_predict")
            if result.status != "insufficient_structural_geometry":
                failures.append(f"{case['name']}: expected insufficient_structural_geometry, got {result.status}")
            has_structural_geometry = False
        if expects_foreground_texture:
            if not analysis.extraction_meta.get("foreground_texture_line_scene"):
                failures.append(f"{case['name']}: expected foreground_texture_line_scene")
            result = predict_vanishing_point(image_path, output_dir=args.output_dir / f"{case['name']}_predict")
            if result.status != "insufficient_structural_geometry":
                failures.append(f"{case['name']}: expected insufficient_structural_geometry, got {result.status}")
            has_structural_geometry = False
        room = analysis.display_lines
        diagram_scene = evidence.diagram_scene
        suppress_lines = evidence.suppress_lines or expects_foreground_texture
        overlay_room = np.zeros((0, 4), dtype=np.float32) if suppress_lines else evidence.room_lines
        overlay_mask = np.zeros(overlay_room.shape[0], dtype=bool) if suppress_lines else evidence.room_inlier_mask
        light = np.zeros((0, 4), dtype=np.float32) if suppress_lines else evidence.light_shadow_lines
        roi = analysis.extraction_meta.get("analysis_roi_xyxy")
        image_width, image_height = analysis.image_size
        image_diag = float(np.hypot(image_width, image_height))
        forbidden = [tuple(map(float, item)) for item in case.get("forbidden_regions", [])]
        min_forbidden_length = float(case.get("forbidden_min_line_length", 0.0))
        max_forbidden_length = case.get("forbidden_max_line_length")
        long_room_fraction = float(case.get("long_room_line_min_fraction", 0.08))
        long_light_fraction = float(case.get("long_light_shadow_line_min_fraction", 0.08))
        long_overlay_room_fraction = float(case.get("long_overlay_room_line_min_fraction", long_room_fraction))
        long_overlay_light_fraction = float(case.get("long_overlay_light_shadow_line_min_fraction", long_light_fraction))
        long_room_count = count_long_lines(room, image_diag * long_room_fraction)
        long_light_count = count_long_lines(light, image_diag * long_light_fraction)
        long_overlay_room_count = count_long_lines(overlay_room, image_diag * long_overlay_room_fraction)
        long_overlay_light_count = count_long_lines(light, image_diag * long_overlay_light_fraction)
        overlay_room_median_length_fraction = line_median_length_fraction(overlay_room, analysis.image_size)
        overlay_room_max_length_fraction = line_max_length_fraction(overlay_room, analysis.image_size)
        overlay_room_coverage, overlay_room_bbox = line_spatial_coverage_fraction(overlay_room, analysis.image_size)
        overlay_light_coverage, overlay_light_bbox = line_spatial_coverage_fraction(light, analysis.image_size)
        light_quality = evidence.context_feature_summary
        room_evidence_quality = str(light_quality.get("room_evidence_quality") or "none")
        light_shadow_evidence_quality = str(light_quality.get("light_shadow_evidence_quality") or "none")
        physical_quality = str(light_quality.get("physical_geometry_evidence_quality") or "none")
        room_bad = forbidden_fraction(
            room,
            forbidden,
            min_line_length=min_forbidden_length,
            max_line_length=float(max_forbidden_length) if max_forbidden_length is not None else None,
        )
        light_bad = forbidden_fraction(
            light,
            forbidden,
            min_line_length=min_forbidden_length,
            max_line_length=float(max_forbidden_length) if max_forbidden_length is not None else None,
        )
        overlay_room_bad = forbidden_fraction(
            overlay_room,
            forbidden,
            min_line_length=min_forbidden_length,
            max_line_length=float(max_forbidden_length) if max_forbidden_length is not None else None,
        )

        if room.shape[0] < int(case.get("min_room_lines", 0)):
            failures.append(f"{case['name']}: room lines {room.shape[0]} < {case['min_room_lines']}")
        if "min_long_room_lines" in case and long_room_count < int(case["min_long_room_lines"]):
            failures.append(
                f"{case['name']}: long room lines {long_room_count} < {case['min_long_room_lines']} "
                f"(threshold={long_room_fraction:.0%} diagonal)"
            )
        if light.shape[0] < int(case.get("min_light_shadow_lines", 0)):
            failures.append(f"{case['name']}: light/shadow lines {light.shape[0]} < {case['min_light_shadow_lines']}")
        if "min_long_light_shadow_lines" in case and long_light_count < int(case["min_long_light_shadow_lines"]):
            failures.append(
                f"{case['name']}: long light/shadow lines {long_light_count} < {case['min_long_light_shadow_lines']} "
                f"(threshold={long_light_fraction:.0%} diagonal)"
            )
        if "max_light_shadow_lines" in case and light.shape[0] > int(case["max_light_shadow_lines"]):
            failures.append(f"{case['name']}: light/shadow lines {light.shape[0]} > {case['max_light_shadow_lines']}")
        if "max_room_lines" in case and room.shape[0] > int(case["max_room_lines"]):
            failures.append(f"{case['name']}: room lines {room.shape[0]} > {case['max_room_lines']}")
        expected_room_quality = case.get("expected_room_evidence_quality")
        if expected_room_quality is not None and room_evidence_quality != str(expected_room_quality):
            failures.append(
                f"{case['name']}: room evidence quality {room_evidence_quality} != {expected_room_quality}"
            )
        expected_light_quality = case.get("expected_light_shadow_evidence_quality")
        if expected_light_quality is not None and light_shadow_evidence_quality != str(expected_light_quality):
            failures.append(
                f"{case['name']}: light/shadow evidence quality {light_shadow_evidence_quality} != {expected_light_quality}"
            )
        expected_physical_quality = case.get("expected_physical_geometry_evidence_quality")
        if expected_physical_quality is not None and physical_quality != str(expected_physical_quality):
            failures.append(
                f"{case['name']}: physical geometry evidence quality {physical_quality} != {expected_physical_quality}"
            )
        if "min_overlay_room_lines" in case and overlay_room.shape[0] < int(case["min_overlay_room_lines"]):
            failures.append(f"{case['name']}: overlay room lines {overlay_room.shape[0]} < {case['min_overlay_room_lines']}")
        if "max_overlay_room_lines" in case and overlay_room.shape[0] > int(case["max_overlay_room_lines"]):
            failures.append(f"{case['name']}: overlay room lines {overlay_room.shape[0]} > {case['max_overlay_room_lines']}")
        if "min_long_overlay_room_lines" in case and long_overlay_room_count < int(case["min_long_overlay_room_lines"]):
            failures.append(
                f"{case['name']}: long overlay room lines {long_overlay_room_count} < {case['min_long_overlay_room_lines']} "
                f"(threshold={long_overlay_room_fraction:.0%} diagonal)"
            )
        if overlay_room.shape[0] > 0:
            min_room_median_length = float(case.get("min_overlay_room_median_length_fraction", 0.12))
            min_room_max_length = float(case.get("min_overlay_room_max_length_fraction", min_room_median_length))
            if overlay_room_median_length_fraction < min_room_median_length:
                failures.append(
                    f"{case['name']}: overlay room median length fraction "
                    f"{overlay_room_median_length_fraction:.3f} < {min_room_median_length:.3f}"
                )
            if overlay_room_max_length_fraction < min_room_max_length:
                failures.append(
                    f"{case['name']}: overlay room max length fraction "
                    f"{overlay_room_max_length_fraction:.3f} < {min_room_max_length:.3f}"
                )
        if "min_long_overlay_light_shadow_lines" in case and long_overlay_light_count < int(case["min_long_overlay_light_shadow_lines"]):
            failures.append(
                f"{case['name']}: long overlay light/shadow lines {long_overlay_light_count} < {case['min_long_overlay_light_shadow_lines']} "
                f"(threshold={long_overlay_light_fraction:.0%} diagonal)"
            )
        if "min_overlay_room_coverage_fraction" in case and overlay_room_coverage < float(case["min_overlay_room_coverage_fraction"]):
            failures.append(
                f"{case['name']}: overlay room coverage {overlay_room_coverage:.0%} < "
                f"{float(case['min_overlay_room_coverage_fraction']):.0%} bbox={overlay_room_bbox}"
            )
        if "min_overlay_light_shadow_coverage_fraction" in case and overlay_light_coverage < float(case["min_overlay_light_shadow_coverage_fraction"]):
            failures.append(
                f"{case['name']}: overlay light/shadow coverage {overlay_light_coverage:.0%} < "
                f"{float(case['min_overlay_light_shadow_coverage_fraction']):.0%} bbox={overlay_light_bbox}"
            )
        if light.shape[0] > 0:
            min_light_length = float(case.get("min_overlay_light_shadow_median_length_fraction", 0.065))
            min_light_support = float(case.get("min_overlay_light_shadow_median_support", 0.42))
            min_light_shadow = float(case.get("min_overlay_light_shadow_median_shadow_score", 18.0))
            min_light_luminance = float(case.get("min_overlay_light_shadow_median_luminance_delta", 45.0))
            light_length = float(light_quality.get("overlay_light_shadow_median_length_fraction") or 0.0)
            light_support = float(light_quality.get("overlay_light_shadow_median_support") or 0.0)
            light_shadow = float(light_quality.get("overlay_light_shadow_median_shadow_score") or 0.0)
            light_luminance = float(light_quality.get("overlay_light_shadow_median_luminance_delta") or 0.0)
            if light_length < min_light_length:
                failures.append(
                    f"{case['name']}: light/shadow median length fraction {light_length:.3f} < {min_light_length:.3f}"
                )
            if light_support < min_light_support:
                failures.append(
                    f"{case['name']}: light/shadow median support {light_support:.2f} < {min_light_support:.2f}"
                )
            if light_shadow < min_light_shadow:
                failures.append(
                    f"{case['name']}: light/shadow median shadow score {light_shadow:.1f} < {min_light_shadow:.1f}"
                )
            if light_luminance < min_light_luminance:
                failures.append(
                    f"{case['name']}: light/shadow median luminance delta {light_luminance:.1f} < {min_light_luminance:.1f}"
                )
        if case.get("require_analysis_roi") and not roi:
            failures.append(f"{case['name']}: expected analysis ROI crop, got full image")
        if case.get("require_no_analysis_roi") and roi:
            failures.append(f"{case['name']}: expected full-image analysis, got ROI {roi}")
        max_room_forbidden_fraction = float(case.get("max_room_forbidden_fraction", args.max_forbidden_fraction))
        max_light_forbidden_fraction = float(case.get("max_light_shadow_forbidden_fraction", args.max_forbidden_fraction))
        if room_bad > max_room_forbidden_fraction:
            failures.append(f"{case['name']}: {room_bad:.0%} room lines overlap forbidden foreground/clutter")
        if "max_overlay_forbidden_fraction" in case and overlay_room_bad > float(case["max_overlay_forbidden_fraction"]):
            failures.append(f"{case['name']}: {overlay_room_bad:.0%} overlay room lines overlap forbidden foreground/clutter")
        if light_bad > max_light_forbidden_fraction:
            failures.append(f"{case['name']}: {light_bad:.0%} light/shadow lines overlap forbidden foreground/clutter")
        for required in case.get("required_overlay_line_regions", []):
            box = tuple(map(float, required["box"]))
            min_count = int(required.get("min_count", 0))
            max_count = required.get("max_count")
            min_length = float(required.get("min_line_length", 0.0))
            hit_count = count_lines_touching_region(overlay_room, box, min_length=min_length)
            if hit_count < min_count:
                failures.append(
                    f"{case['name']}: overlay lines in required region {list(box)} "
                    f"{hit_count} < {min_count}"
                )
            if max_count is not None and hit_count > int(max_count):
                failures.append(
                    f"{case['name']}: overlay lines in required region {list(box)} "
                    f"{hit_count} > {int(max_count)}"
                )

        overlay_output = args.output_dir / f"{case['name']}_physical_geometry.png"
        save_physical_geometry_overlay(
            image_path=image_path,
            room_lines=overlay_room,
            room_inlier_mask=overlay_mask,
            light_shadow_lines=light,
            output_path=overlay_output,
            metrics={
                "weighted_inlier_ratio": 0.0,
                "context_only": not has_structural_geometry,
                "pre_annotated": expects_pre_annotated,
                "natural_texture": bool(analysis.extraction_meta.get("natural_horizontal_texture_scene")),
                "diagram_scene": diagram_scene,
                **evidence.context_feature_summary,
            },
            analysis_roi_xyxy=roi,
        )
        if physical_quality == "weak":
            strict_color_pixels = count_strict_vp_overlay_pixels(overlay_output)
            if strict_color_pixels > 25:
                failures.append(
                    f"{case['name']}: weak geometry overlay uses strict blue/orange VP colors "
                    f"({strict_color_pixels} pixels)"
                )
        if "min_strict_vp_overlay_pixels" in case:
            strict_color_pixels = count_strict_vp_overlay_pixels(overlay_output)
            if strict_color_pixels < int(case["min_strict_vp_overlay_pixels"]):
                failures.append(
                    f"{case['name']}: strict VP overlay pixels {strict_color_pixels} < "
                    f"{case['min_strict_vp_overlay_pixels']}"
                )
        contact_sheet_items.append((case["name"], overlay_output))
        print(
            f"{case['name']}: room={room.shape[0]} overlay_room={overlay_room.shape[0]} light_shadow={light.shape[0]} "
            f"long_room={long_room_count} long_overlay_room={long_overlay_room_count} long_light={long_light_count} "
            f"room_len={overlay_room_median_length_fraction:.3f} "
            f"coverage_room={overlay_room_coverage:.0%} coverage_light={overlay_light_coverage:.0%} "
            f"light_support={float(light_quality.get('overlay_light_shadow_median_support') or 0.0):.2f} "
            f"light_lum={float(light_quality.get('overlay_light_shadow_median_luminance_delta') or 0.0):.0f} "
            f"forbidden_room={room_bad:.0%} forbidden_light={light_bad:.0%}"
            f"{' roi=' + str(roi) if roi else ''}"
        )

    write_contact_sheet(contact_sheet_items, args.output_dir / "contact_sheet.jpg")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        return 1
    print(f"OK: checked {len(manifest['cases'])} physical-geometry stress case(s).")
    return 0


def write_contact_sheet(items: list[tuple[str, Path]], output_path: Path) -> None:
    if not items:
        return
    thumb_w = 360
    label_h = 42
    gap = 18
    cols = 3
    rows = int(np.ceil(len(items) / cols))
    sheet_w = cols * thumb_w + (cols + 1) * gap
    sheet_h = rows * (thumb_w + label_h) + (rows + 1) * gap
    sheet = Image.new("RGB", (sheet_w, sheet_h), (242, 242, 238))
    draw = ImageDraw.Draw(sheet)
    for idx, (name, path) in enumerate(items):
        if not path.exists():
            continue
        row = idx // cols
        col = idx % cols
        x = gap + col * (thumb_w + gap)
        y = gap + row * (thumb_w + label_h + gap)
        image = Image.open(path).convert("RGB")
        image.thumbnail((thumb_w, thumb_w), Image.Resampling.LANCZOS)
        frame = Image.new("RGB", (thumb_w, thumb_w), (255, 255, 255))
        ox = (thumb_w - image.width) // 2
        oy = (thumb_w - image.height) // 2
        frame.paste(image, (ox, oy))
        sheet.paste(frame, (x, y))
        draw.text((x + 8, y + thumb_w + 8), name[:46], fill=(20, 24, 32))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=92)


def count_strict_vp_overlay_pixels(path: Path) -> int:
    """Count strict VP colors that should not appear in weak/review-only overlays."""
    if not path.exists():
        return 0
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    blue = (rgb[:, :, 0] == 41) & (rgb[:, :, 1] == 121) & (rgb[:, :, 2] == 255)
    orange = (rgb[:, :, 0] == 255) & (rgb[:, :, 1] == 116) & (rgb[:, :, 2] == 64)
    return int(blue.sum() + orange.sum())


def forbidden_fraction(
    lines: np.ndarray,
    regions: list[tuple[float, float, float, float]],
    min_line_length: float = 0.0,
    max_line_length: float | None = None,
) -> float:
    if lines.size == 0 or not regions:
        return 0.0
    bad = 0
    checked = 0
    for line in np.asarray(lines, dtype=np.float32).reshape(-1, 4):
        length = float(np.hypot(float(line[2] - line[0]), float(line[3] - line[1])))
        if length < min_line_length:
            continue
        if max_line_length is not None and length > max_line_length:
            continue
        checked += 1
        if line_region_fraction(line, regions) > 0.20:
            bad += 1
    return bad / max(1, checked)


def count_long_lines(lines: np.ndarray, min_length: float) -> int:
    if lines.size == 0:
        return 0
    lengths = np.linalg.norm(lines[:, :2] - lines[:, 2:], axis=1)
    return int(np.count_nonzero(lengths >= min_length))


def line_median_length_fraction(lines: np.ndarray, image_size: tuple[int, int]) -> float:
    values = line_length_fractions(lines, image_size)
    return round(float(np.median(values)), 4) if values.size else 0.0


def line_max_length_fraction(lines: np.ndarray, image_size: tuple[int, int]) -> float:
    values = line_length_fractions(lines, image_size)
    return round(float(np.max(values)), 4) if values.size else 0.0


def line_length_fractions(lines: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    width, height = image_size
    diag = float(np.hypot(width, height))
    lengths = np.hypot(arr[:, 2] - arr[:, 0], arr[:, 3] - arr[:, 1])
    return lengths / max(diag, 1.0)


def count_lines_touching_region(
    lines: np.ndarray,
    region: tuple[float, float, float, float],
    min_length: float,
) -> int:
    if lines.size == 0:
        return 0
    count = 0
    for line in np.asarray(lines, dtype=np.float32).reshape(-1, 4):
        length = float(np.hypot(float(line[2] - line[0]), float(line[3] - line[1])))
        if length < min_length:
            continue
        if line_region_fraction(line, [region]) > 0.0:
            count += 1
    return count


def line_region_fraction(line: np.ndarray, regions: list[tuple[float, float, float, float]]) -> float:
    x1, y1, x2, y2 = [float(v) for v in line]
    samples = 0
    inside = 0
    for t in np.linspace(0.08, 0.92, 15):
        x = x1 + (x2 - x1) * float(t)
        y = y1 + (y2 - y1) * float(t)
        samples += 1
        if any(x >= rx1 and x <= rx2 and y >= ry1 and y <= ry2 for rx1, ry1, rx2, ry2 in regions):
            inside += 1
    return inside / samples if samples else 0.0


if __name__ == "__main__":
    raise SystemExit(main())
