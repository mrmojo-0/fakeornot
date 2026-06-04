#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from geo_forensics.modules.vanishing_point import (
    analyze_vanishing_point,
    select_physical_geometry_evidence,
)
from scripts.audit_physical_geometry_gallery import audit_status


def main() -> int:
    parser = argparse.ArgumentParser(description="Check mixed real/gallery physical-geometry audit expectations.")
    parser.add_argument("--manifest", type=Path, default=Path("samples/mixed_geometry_audit_manifest.json"))
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    failures: list[str] = []
    checked = 0
    skipped = 0
    for case in manifest["cases"]:
        image_path = Path(case["image"]).expanduser()
        if not image_path.exists():
            if case.get("optional"):
                skipped += 1
                print(f"SKIP: {case['name']} missing optional image {image_path}")
                continue
            failures.append(f"{case['name']}: missing image {image_path}")
            continue
        checked += 1
        row = analyze_case(image_path)
        validate_case(case, row, failures)
        print(
            f"{case['name']}: status={row['status']} room={row['overlay_room_lines']} "
            f"light={row['light_shadow_lines']} display={row['display_lines']}"
        )

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        return 1
    print(f"OK: checked {checked} mixed geometry audit case(s); skipped {skipped} optional case(s).")
    return 0


def analyze_case(image_path: Path) -> dict[str, Any]:
    analysis = analyze_vanishing_point(image_path)
    evidence = select_physical_geometry_evidence(analysis, image_path=image_path)
    has_structural = evidence.has_structural_geometry
    pre_annotated = evidence.pre_annotated
    natural_texture = evidence.natural_texture
    diagram_scene = evidence.diagram_scene
    short_foreground_contour = bool(analysis.extraction_meta.get("short_foreground_contour_scene"))
    summary = evidence.context_feature_summary
    return {
        "status": audit_status(
            has_structural=has_structural,
            pre_annotated=pre_annotated,
            natural_texture=natural_texture,
            diagram_scene=diagram_scene,
            short_foreground_contour=short_foreground_contour,
            physical_quality=str(summary.get("physical_geometry_evidence_quality") or "none"),
        ),
        "overlay_room_lines": int(evidence.room_lines.shape[0]),
        "light_shadow_lines": int(evidence.light_shadow_lines.shape[0]),
        "room_evidence_quality": str(summary.get("room_evidence_quality") or "none"),
        "light_shadow_evidence_quality": str(summary.get("light_shadow_evidence_quality") or "none"),
        "physical_geometry_evidence_quality": str(summary.get("physical_geometry_evidence_quality") or "none"),
        "display_lines": int(analysis.display_lines.shape[0]),
        "structural_lines": int(analysis.lines.shape[0]),
        "pre_annotated": pre_annotated,
        "natural_texture": natural_texture,
        "diagram_scene": diagram_scene,
        "short_foreground_contour": short_foreground_contour,
    }


def validate_case(case: dict[str, Any], row: dict[str, Any], failures: list[str]) -> None:
    name = str(case["name"])
    expected_status = case.get("expected_status")
    if expected_status is not None and row["status"] != expected_status:
        failures.append(f"{name}: expected status {expected_status}, got {row['status']}")
    for field in ("overlay_room_lines", "light_shadow_lines", "display_lines", "structural_lines"):
        if f"min_{field}" in case and int(row[field]) < int(case[f"min_{field}"]):
            failures.append(f"{name}: {field} {row[field]} < {case[f'min_{field}']}")
        if f"max_{field}" in case and int(row[field]) > int(case[f"max_{field}"]):
            failures.append(f"{name}: {field} {row[field]} > {case[f'max_{field}']}")
    for field in ("room_evidence_quality", "light_shadow_evidence_quality", "physical_geometry_evidence_quality"):
        expected = case.get(f"expected_{field}")
        if expected is not None and row[field] != expected:
            failures.append(f"{name}: expected {field} {expected}, got {row[field]}")


if __name__ == "__main__":
    raise SystemExit(main())
