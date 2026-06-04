#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from geo_forensics.modules.vanishing_point import (
    analyze_vanishing_point,
    select_physical_geometry_evidence,
)
from geo_forensics.visualization.physical_geometry_overlay import save_physical_geometry_overlay


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a visual audit sheet for physical-geometry line extraction.")
    parser.add_argument("paths", nargs="+", type=Path, help="Image files or directories to audit.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/physical_geometry_gallery_audit"))
    parser.add_argument("--max-images", type=int, default=80)
    args = parser.parse_args()

    images = discover_images(args.paths)[: args.max_images]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    contact_items: list[tuple[str, Path]] = []
    for idx, image_path in enumerate(images):
        name = stable_name(idx, image_path)
        overlay_path = args.output_dir / f"{name}_physical_geometry.png"
        row: dict[str, Any] = {
            "name": image_path.name,
            "path": str(image_path),
            "overlay": str(overlay_path),
        }
        try:
            analysis = analyze_vanishing_point(image_path)
            evidence = select_physical_geometry_evidence(analysis, image_path=image_path)
            has_structural = evidence.has_structural_geometry
            pre_annotated = evidence.pre_annotated
            natural_texture = evidence.natural_texture
            diagram_scene = evidence.diagram_scene
            short_foreground_contour = bool(analysis.extraction_meta.get("short_foreground_contour_scene"))
            overlay_room = evidence.room_lines
            light = evidence.light_shadow_lines
            summary = evidence.context_feature_summary
            room_quality = str(summary.get("room_evidence_quality") or "none")
            light_quality = str(summary.get("light_shadow_evidence_quality") or "none")
            physical_quality = str(summary.get("physical_geometry_evidence_quality") or "none")

            save_physical_geometry_overlay(
                image_path=image_path,
                room_lines=overlay_room,
                room_inlier_mask=evidence.room_inlier_mask,
                light_shadow_lines=light,
                output_path=overlay_path,
                metrics={
                    "weighted_inlier_ratio": analysis.weighted_inlier_ratio,
                    "fake_probability": analysis.fake_probability,
                    "context_only": not has_structural,
                    "pre_annotated": pre_annotated,
                    "natural_texture": natural_texture,
                    "diagram_scene": diagram_scene,
                    **evidence.context_feature_summary,
                },
                foreground_boxes=analysis.foreground_boxes,
                analysis_roi_xyxy=analysis.extraction_meta.get("analysis_roi_xyxy"),
            )
            row.update(
                {
                    "status": audit_status(
                        has_structural=has_structural,
                        pre_annotated=pre_annotated,
                        natural_texture=natural_texture,
                        diagram_scene=diagram_scene,
                        short_foreground_contour=short_foreground_contour,
                        physical_quality=physical_quality,
                    ),
                    "room_evidence_quality": room_quality,
                    "light_shadow_evidence_quality": light_quality,
                    "physical_geometry_evidence_quality": physical_quality,
                    "overlay_room_coverage_fraction": float(summary.get("overlay_room_coverage_fraction") or 0.0),
                    "overlay_light_shadow_coverage_fraction": float(summary.get("overlay_light_shadow_coverage_fraction") or 0.0),
                    "overlay_room_median_length_fraction": line_median_length_fraction(overlay_room, analysis.image_size),
                    "overlay_room_max_length_fraction": line_max_length_fraction(overlay_room, analysis.image_size),
                    "overlay_light_shadow_median_length_fraction": float(
                        summary.get("overlay_light_shadow_median_length_fraction") or 0.0
                    ),
                    "overlay_light_shadow_median_support": float(summary.get("overlay_light_shadow_median_support") or 0.0),
                    "overlay_light_shadow_median_shadow_score": float(
                        summary.get("overlay_light_shadow_median_shadow_score") or 0.0
                    ),
                    "overlay_light_shadow_median_luminance_delta": float(
                        summary.get("overlay_light_shadow_median_luminance_delta") or 0.0
                    ),
                    "suppressed_context_room_lines": int(summary.get("suppressed_context_room_lines") or 0),
                    "image_size": list(analysis.image_size),
                    "structural_lines": int(analysis.lines.shape[0]),
                    "display_lines": int(analysis.display_lines.shape[0]),
                    "overlay_room_lines": int(overlay_room.shape[0]),
                    "light_shadow_lines": int(light.shape[0]),
                    "foreground_boxes": int(analysis.foreground_boxes.shape[0]),
                    "natural_texture": natural_texture,
                    "pre_annotated": pre_annotated,
                    "diagram_scene": diagram_scene,
                    "soft_texture": bool(analysis.extraction_meta.get("unstructured_soft_texture_closeup")),
                    "short_foreground_contour": short_foreground_contour,
                    "weighted_inlier_ratio": float(analysis.weighted_inlier_ratio),
                    "inlier_ratio": float(analysis.inlier_ratio),
                }
            )
        except Exception as exc:
            row.update({"status": "error", "error": str(exc)})
        rows.append(row)
        if overlay_path.exists():
            label = (
                f"{image_path.name} | room={row.get('overlay_room_lines', 0)} "
                f"light={row.get('light_shadow_lines', 0)} {row.get('physical_geometry_evidence_quality', 'none')} {row.get('status', 'error')}"
            )
            contact_items.append((label, overlay_path))

    (args.output_dir / "report.json").write_text(json.dumps({"images": rows}, indent=2) + "\n", encoding="utf-8")
    write_contact_sheet(contact_items, args.output_dir / "contact_sheet.jpg")
    for row in rows:
        print(
            f"{row['name']}: status={row.get('status')} room={row.get('overlay_room_lines', 0)} "
            f"light={row.get('light_shadow_lines', 0)} display={row.get('display_lines', 0)} "
            f"room_len={float(row.get('overlay_room_median_length_fraction') or 0.0):.3f} "
            f"light_len={float(row.get('overlay_light_shadow_median_length_fraction') or 0.0):.3f}"
        )
    print(f"Wrote {args.output_dir / 'report.json'}")
    print(f"Wrote {args.output_dir / 'contact_sheet.jpg'}")
    return 0


def audit_status(
    *,
    has_structural: bool,
    pre_annotated: bool,
    natural_texture: bool,
    diagram_scene: bool,
    short_foreground_contour: bool,
    physical_quality: str = "none",
) -> str:
    if pre_annotated:
        return "pre_annotated"
    if natural_texture:
        return "natural_texture"
    if diagram_scene:
        return "diagram_scene"
    if short_foreground_contour:
        return "suppressed_foreground_contour"
    if physical_quality == "room_and_light":
        return "ok_room_and_light"
    if physical_quality == "room":
        return "ok_room"
    if physical_quality == "light_shadow":
        return "ok_light_shadow"
    if physical_quality == "weak":
        return "weak_geometry"
    if physical_quality == "none":
        return "no_geometry"
    return "ok" if has_structural else "context_only"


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


def discover_images(paths: list[Path]) -> list[Path]:
    images: list[Path] = []
    for path in paths:
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            images.append(path)
        elif path.is_dir():
            images.extend(sorted(item for item in path.rglob("*") if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES))
    seen: set[Path] = set()
    unique: list[Path] = []
    for image in images:
        resolved = image.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(image)
    return unique


def stable_name(index: int, image_path: Path) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", image_path.stem).strip("._") or "image"
    return f"{index:03d}_{stem[:60]}"


def write_contact_sheet(items: list[tuple[str, Path]], output_path: Path) -> None:
    if not items:
        return
    thumb_w = 380
    label_h = 52
    gap = 18
    cols = 3
    rows = int(np.ceil(len(items) / cols))
    sheet_w = cols * thumb_w + (cols + 1) * gap
    sheet_h = rows * (thumb_w + label_h) + (rows + 1) * gap
    sheet = Image.new("RGB", (sheet_w, sheet_h), (242, 242, 238))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, path) in enumerate(items):
        row = idx // cols
        col = idx % cols
        x = gap + col * (thumb_w + gap)
        y = gap + row * (thumb_w + label_h + gap)
        image = Image.open(path).convert("RGB")
        image.thumbnail((thumb_w, thumb_w), Image.Resampling.LANCZOS)
        frame = Image.new("RGB", (thumb_w, thumb_w), (255, 255, 255))
        frame.paste(image, ((thumb_w - image.width) // 2, (thumb_w - image.height) // 2))
        sheet.paste(frame, (x, y))
        draw.text((x + 8, y + thumb_w + 8), label[:58], fill=(20, 24, 32))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=92)


if __name__ == "__main__":
    raise SystemExit(main())
