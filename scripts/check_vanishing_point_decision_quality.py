#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from geo_forensics.ensemble import combine_module_results
from geo_forensics.modules.vanishing_point import (
    analyze_vanishing_point,
    predict_vanishing_point,
    select_physical_geometry_evidence,
)
from geo_forensics.visualization.physical_geometry_overlay import save_physical_geometry_overlay


def count_strict_vp_overlay_pixels(path: Path) -> int:
    if not path.exists():
        return 0
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    blue = (rgb[:, :, 0] == 41) & (rgb[:, :, 1] == 121) & (rgb[:, :, 2] == 255)
    orange = (rgb[:, :, 0] == 255) & (rgb[:, :, 1] == 116) & (rgb[:, :, 2] == 64)
    return int(blue.sum() + orange.sum())


def main() -> int:
    parser = argparse.ArgumentParser(description="Check coherent vs inconsistent vanishing-point decisions.")
    parser.add_argument("--manifest", type=Path, default=Path("samples/vanishing_point_decision/manifest.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/vanishing_point_decision_quality"))
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    for case in manifest["cases"]:
        image_path = Path(case["image"])
        analysis = analyze_vanishing_point(image_path)
        evidence = select_physical_geometry_evidence(analysis, image_path=image_path)
        fake_probability = float(analysis.fake_probability)
        weighted = float(analysis.weighted_inlier_ratio)
        inlier = float(analysis.inlier_ratio)
        vp_lines = int(analysis.lines.shape[0])
        display_lines = int(analysis.display_lines.shape[0])

        if vp_lines < int(case.get("min_vp_lines", 0)):
            failures.append(f"{case['name']}: VP lines {vp_lines} < {case['min_vp_lines']}")
        if display_lines < int(case.get("min_display_lines", 0)):
            failures.append(f"{case['name']}: display lines {display_lines} < {case['min_display_lines']}")
        if "min_weighted_inlier_ratio" in case and weighted < float(case["min_weighted_inlier_ratio"]):
            failures.append(f"{case['name']}: weighted inlier ratio {weighted:.3f} < {case['min_weighted_inlier_ratio']}")
        if "max_weighted_inlier_ratio" in case and weighted > float(case["max_weighted_inlier_ratio"]):
            failures.append(f"{case['name']}: weighted inlier ratio {weighted:.3f} > {case['max_weighted_inlier_ratio']}")
        if "min_inlier_ratio" in case and inlier < float(case["min_inlier_ratio"]):
            failures.append(f"{case['name']}: inlier ratio {inlier:.3f} < {case['min_inlier_ratio']}")
        if "max_fake_probability" in case and fake_probability > float(case["max_fake_probability"]):
            failures.append(f"{case['name']}: p(fake) {fake_probability:.3f} > {case['max_fake_probability']}")
        if "min_fake_probability" in case and fake_probability < float(case["min_fake_probability"]):
            failures.append(f"{case['name']}: p(fake) {fake_probability:.3f} < {case['min_fake_probability']}")

        if "expected_context_vp_status" in case:
            result = predict_vanishing_point(image_path, output_dir=args.output_dir / f"{case['name']}_predict")
            summary = result.feature_summary
            context_status = summary.get("context_vp_status")
            context_count = int(summary.get("context_room_lines") or 0)
            context_inliers = int(summary.get("context_vp_inlier_lines") or 0)
            context_outliers = int(summary.get("context_vp_outlier_lines") or 0)
            context_fake = summary.get("context_vp_fake_probability")
            final = combine_module_results({"vanishing_point": result.to_dict()})
            if result.status != case.get("expected_status", "insufficient_structural_geometry"):
                failures.append(f"{case['name']}: status {result.status} != {case.get('expected_status')}")
            if context_status != case["expected_context_vp_status"]:
                failures.append(
                    f"{case['name']}: context_vp_status {context_status} != {case['expected_context_vp_status']}"
                )
            if context_count < int(case.get("min_context_room_lines", 0)):
                failures.append(f"{case['name']}: context room lines {context_count} < {case['min_context_room_lines']}")
            if context_inliers < int(case.get("min_context_inlier_lines", 0)):
                failures.append(
                    f"{case['name']}: context inlier lines {context_inliers} < {case['min_context_inlier_lines']}"
                )
            if context_outliers < int(case.get("min_context_outlier_lines", 0)):
                failures.append(
                    f"{case['name']}: context outlier lines {context_outliers} < {case['min_context_outlier_lines']}"
                )
            if "min_context_fake_probability" in case and (
                context_fake is None or float(context_fake) < float(case["min_context_fake_probability"])
            ):
                failures.append(
                    f"{case['name']}: context p(fake) {context_fake} < {case['min_context_fake_probability']}"
                )
            if "max_context_fake_probability" in case and context_fake is not None and float(context_fake) > float(
                case["max_context_fake_probability"]
            ):
                failures.append(
                    f"{case['name']}: context p(fake) {float(context_fake):.3f} > {case['max_context_fake_probability']}"
                )
            if case["expected_context_vp_status"] == "weak_convergence":
                reasons = final.get("user_verdict", {}).get("primary_reasons") or []
                if not any("плохо собираются" in reason or "подозрительный контекст" in reason for reason in reasons):
                    failures.append(f"{case['name']}: weak context VP is not exposed as a primary reason")
            if case["expected_context_vp_status"] == "coherent":
                reasons = final.get("user_verdict", {}).get("primary_reasons") or []
                if any("плохо собираются" in reason or "подозрительный контекст" in reason for reason in reasons):
                    failures.append(f"{case['name']}: coherent context VP leaked into primary reasons")

        overlay_path = args.output_dir / f"{case['name']}_physical_geometry.png"
        save_physical_geometry_overlay(
            image_path=image_path,
            room_lines=evidence.room_lines,
            room_inlier_mask=evidence.room_inlier_mask,
            light_shadow_lines=evidence.light_shadow_lines,
            output_path=overlay_path,
            metrics={
                "weighted_inlier_ratio": weighted,
                "fake_probability": fake_probability,
                "context_only": not evidence.has_structural_geometry,
                "pre_annotated": evidence.pre_annotated,
                "natural_texture": evidence.natural_texture,
                "diagram_scene": evidence.diagram_scene,
                **evidence.context_feature_summary,
            },
            foreground_boxes=analysis.foreground_boxes,
            analysis_roi_xyxy=analysis.extraction_meta.get("analysis_roi_xyxy"),
        )
        if evidence.context_feature_summary.get("physical_geometry_evidence_quality") == "weak":
            strict_pixels = count_strict_vp_overlay_pixels(overlay_path)
            if strict_pixels > 25:
                failures.append(
                    f"{case['name']}: weak/context overlay uses strict blue/orange VP colors ({strict_pixels} pixels)"
                )
        print(
            f"{case['name']}: expected={case['expected']} p_fake={fake_probability:.3f} "
            f"weighted={weighted:.3f} inlier={inlier:.3f} "
            f"vp_lines={vp_lines} display={display_lines}"
        )

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        return 1
    print(f"OK: checked {len(manifest['cases'])} vanishing-point decision case(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
