#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


FORBIDDEN_UI_VISUALS = {
    "lines.png",
    "line_mask.png",
    "line_saliency.png",
    "perspective_fields.png",
    "perspective_latitude.png",
    "perspective_gravity.png",
    "perspective_gradcam.png",
    "vanishing_point.png",
    "object_shadow_masks.png",
    "object_shadow_gradcam.png",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate user-facing physical-geometry result artifacts.")
    parser.add_argument("images", nargs="*", type=Path, help="Input images whose outputs/<stem>/result.json should be checked.")
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--web", type=Path, default=Path("web/index.html"))
    parser.add_argument("--expect-fake", action="store_true", help="Require the final user verdict to be likely fake.")
    args = parser.parse_args()

    images = args.images or sorted(
        path
        for path in Path(".").iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    allowed_visuals = parse_allowed_visuals(args.web)
    web_text = args.web.read_text(encoding="utf-8")
    problems: list[str] = []
    forbidden_allowed = sorted(FORBIDDEN_UI_VISUALS & allowed_visuals)
    if forbidden_allowed:
        problems.append(f"UI allowlist exposes technical/noisy visuals: {', '.join(forbidden_allowed)}")
    if "physical_geometry.png" not in allowed_visuals:
        problems.append("UI allowlist must expose physical_geometry.png.")
    required_hint_terms = ("Желтая рамка", "сплошные отрезки", "белыми точками")
    if not all(term in web_text for term in required_hint_terms):
        problems.append("UI hint must explain the analysis frame, solid checked lines, and white endpoints.")

    for image in images:
        result_path = args.output_root / image.stem / "result.json"
        if not result_path.exists():
            problems.append(f"{image.name}: missing {result_path}")
            continue
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        verdict = payload.get("final", {}).get("user_verdict", {})
        if args.expect_fake and verdict.get("status") != "likely_fake":
            problems.append(f"{image.name}: expected likely_fake, got {verdict.get('status')}")
        if payload.get("final", {}).get("fake_probability") is None:
            problems.append(f"{image.name}: final fake_probability is missing")

        vp = payload.get("modules", {}).get("vanishing_point", {})
        overlay_urls = vp.get("overlay_urls") or []
        if not any(url.endswith("/physical_geometry.png") for url in overlay_urls):
            problems.append(f"{image.name}: vanishing_point result has no physical_geometry.png overlay")
        for module_name, module in (payload.get("modules") or {}).items():
            for field in ("overlays", "overlay_urls"):
                leaked = sorted({Path(url).name for url in module.get(field) or [] if Path(url).name in FORBIDDEN_UI_VISUALS})
                if leaked:
                    problems.append(
                        f"{image.name}: {module_name}.{field} exposes technical/noisy visuals: {', '.join(leaked)}"
                    )
                unexpected = sorted({Path(url).name for url in module.get(field) or [] if Path(url).name not in allowed_visuals})
                if unexpected:
                    problems.append(
                        f"{image.name}: {module_name}.{field} exposes non-public visuals: {', '.join(unexpected)}"
                    )
        vp_summary = vp.get("feature_summary") or {}
        for key in (
            "overlay_room_lines",
            "overlay_room_coverage_fraction",
            "overlay_room_bbox_xyxy",
            "overlay_light_shadow_lines",
            "overlay_light_shadow_coverage_fraction",
            "overlay_light_shadow_bbox_xyxy",
            "overlay_light_shadow_median_length_fraction",
            "overlay_light_shadow_median_support",
            "overlay_light_shadow_median_shadow_score",
            "overlay_light_shadow_median_luminance_delta",
            "overlay_light_shadow_median_chroma_delta",
            "room_evidence_quality",
            "light_shadow_evidence_quality",
            "physical_geometry_evidence_quality",
        ):
            if key not in vp_summary:
                problems.append(f"{image.name}: vanishing_point summary lacks {key}")
        context_count = int(vp_summary.get("context_room_lines") or 0)
        user_verdict = payload.get("final", {}).get("user_verdict", {})
        verdict_items: list[str] = []
        for section in ("primary_reasons", "counter_evidence", "review_notes"):
            verdict_items.extend(user_verdict.get(section) or [])
        verdict_text = " ".join(verdict_items).lower()
        if context_count >= 3:
            if not vp_summary.get("context_vp_status"):
                problems.append(f"{image.name}: context room lines lack context_vp_status diagnostics")
            if int(vp_summary.get("context_vp_line_count") or 0) != context_count:
                problems.append(f"{image.name}: context_vp_line_count does not match context_room_lines")
            if "сход" not in verdict_text and "направления" not in verdict_text:
                problems.append(f"{image.name}: user verdict does not explain context line convergence")
        if vp_summary.get("physical_geometry_evidence_quality") in {"light_shadow", "room_and_light"}:
            if "свет" not in verdict_text and "тень" not in verdict_text:
                problems.append(f"{image.name}: user verdict does not explain light/shadow evidence")
        physical_path = args.output_root / image.stem / "overlays" / "physical_geometry.png"
        if not physical_path.exists():
            problems.append(f"{image.name}: missing {physical_path}")
        overlay_dir = args.output_root / image.stem / "overlays"
        if overlay_dir.exists():
            public_files = sorted(path.name for path in overlay_dir.iterdir() if path.is_file())
            unexpected_files = sorted(name for name in public_files if name not in allowed_visuals)
            if unexpected_files:
                problems.append(
                    f"{image.name}: output overlay directory contains non-public debug visuals: {', '.join(unexpected_files)}"
                )

        ui_urls = simulate_ui_visuals(payload, allowed_visuals)
        if not any(url.endswith("/physical_geometry.png") for url in ui_urls):
            problems.append(f"{image.name}: UI simulation does not show physical_geometry.png")
        noisy = sorted({Path(url).name for url in ui_urls if Path(url).name in FORBIDDEN_UI_VISUALS})
        if noisy:
            problems.append(f"{image.name}: UI simulation shows noisy visuals: {', '.join(noisy)}")

    if problems:
        for problem in problems:
            print(f"FAIL: {problem}")
        return 1
    print(f"OK: checked {len(images)} result(s); UI exposes only physical_geometry.png as the analysis overlay.")
    return 0


def parse_allowed_visuals(web_path: Path) -> set[str]:
    text = web_path.read_text(encoding="utf-8")
    match = re.search(r"allowedVisuals\s*=\s*new Set\(\[(.*?)\]\)", text, flags=re.S)
    if not match:
        return set()
    return set(re.findall(r'"([^"]+)"', match.group(1)))


def simulate_ui_visuals(payload: dict, allowed_visuals: set[str]) -> list[str]:
    urls: list[str] = []
    output_dir = payload.get("output_dir")
    if isinstance(output_dir, str):
        urls.append(f"/{output_dir}/input.jpg")
    modules = payload.get("modules") or {}
    requested = payload.get("modules_requested") or []
    for name in requested:
        module = modules.get(name) or {}
        for url in module.get("overlay_urls") or []:
            if Path(url).name in allowed_visuals:
                urls.append(url)
    return urls


if __name__ == "__main__":
    raise SystemExit(main())
