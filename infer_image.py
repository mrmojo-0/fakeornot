from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from geo_forensics.config import CATEGORIES, DEFAULT_MODULES, MODULES, OUTPUTS_DIR
from geo_forensics.ensemble import combine_module_results
from geo_forensics.io import (
    add_overlay_urls,
    parse_modules,
    prepare_output_dir,
    relpath,
    resolve_device,
    seed_everything,
    sha256_file,
    utc_now_iso,
    write_json,
    write_summary,
)
from geo_forensics.modules.line_segment import predict_line_segment
from geo_forensics.modules.lighting_geometry import predict_lighting_geometry
from geo_forensics.modules.object_shadow import predict_object_shadow
from geo_forensics.modules.perspective_fields import predict_perspective_fields
from geo_forensics.modules.prequalifier import predict_prequalifier
from geo_forensics.modules.vanishing_point import predict_vanishing_point
from geo_forensics.types import not_requested_result, unavailable_result


def run_inference(
    image_path: Path,
    category: str = "combined",
    device_name: str = "auto",
    modules: list[str] | None = None,
    output_root: Path = OUTPUTS_DIR,
    output_name: str | None = None,
    shadow_mask_path: Path | None = None,
    object_mask_path: Path | None = None,
    auto_masks: str = "ssisv2",
    line_extractor: str = "auto",
    save_features: bool = False,
    save_debug_overlays: bool = False,
) -> dict[str, Any]:
    seed_everything(123)
    image_path = image_path.expanduser().resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if category not in CATEGORIES:
        raise ValueError(f"category must be one of: {', '.join(CATEGORIES)}")
    requested_modules = modules or list(DEFAULT_MODULES)
    device = resolve_device(device_name)
    out_dir = prepare_output_dir(image_path, output_root, output_name=output_name)

    module_results = {name: not_requested_result() for name in MODULES}
    for module_name in requested_modules:
        try:
            if module_name == "vanishing_point":
                result = predict_vanishing_point(
                    image_path,
                    output_dir=out_dir,
                    save_debug_overlays=save_debug_overlays,
                )
            elif module_name == "line_segment":
                result = predict_line_segment(
                    image_path,
                    category,
                    device,
                    line_extractor=line_extractor,
                    output_dir=out_dir,
                    save_features=save_features,
                    save_debug_overlays=save_debug_overlays,
                )
            elif module_name == "perspective_fields":
                result = predict_perspective_fields(
                    image_path,
                    category,
                    device,
                    output_dir=out_dir,
                    save_features=save_features,
                    save_debug_overlays=save_debug_overlays,
                )
            elif module_name == "lighting_geometry":
                result = predict_lighting_geometry(
                    image_path,
                    output_dir=out_dir,
                    save_debug_overlays=save_debug_overlays,
                )
            elif module_name == "object_shadow":
                result = predict_object_shadow(
                    image_path,
                    category,
                    device,
                    shadow_mask_path=shadow_mask_path,
                    object_mask_path=object_mask_path,
                    auto_masks=auto_masks,
                    output_dir=out_dir,
                    save_features=save_features,
                    save_debug_overlays=save_debug_overlays,
                )
            elif module_name == "prequalifier":
                result = predict_prequalifier(image_path, category, device, output_dir=out_dir)
            else:
                result = unavailable_result("not_requested")
        except Exception as exc:
            notes = [str(exc)]
            if str(device) == "mps":
                notes.append("MPS failed for this operation. Rerun with --device cpu.")
            result = unavailable_result("error", notes=notes)
        module_results[module_name] = result

    modules_payload = {name: result.to_dict() for name, result in module_results.items()}
    modules_payload = add_overlay_urls({"modules": modules_payload})["modules"]
    final = combine_module_results(modules_payload)
    payload: dict[str, Any] = {
        "image": relpath(image_path) or str(image_path),
        "image_sha256": sha256_file(image_path),
        "category": category,
        "device": str(device),
        "created_at": utc_now_iso(),
        "output_dir": relpath(out_dir) or str(out_dir),
        "modules_requested": requested_modules,
        "modules": modules_payload,
        "final": final,
    }
    write_json(out_dir / "result.json", payload)
    write_summary(out_dir / "summary.txt", payload)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run geometry-based AI image forensics on one image.")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--category", choices=CATEGORIES, default="combined")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--modules", default=",".join(DEFAULT_MODULES))
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--shadow-mask", type=Path)
    parser.add_argument("--object-mask", type=Path)
    parser.add_argument("--auto-masks", choices=("none", "ssisv2"), default="ssisv2")
    parser.add_argument("--line-extractor", choices=("auto", "deeplsd", "opencv"), default="auto")
    parser.add_argument("--save-features", action="store_true")
    parser.add_argument("--save-debug-overlays", action="store_true", help="Write technical diagnostic overlays in addition to the user-facing physical geometry layer.")
    parser.add_argument("--json-only", action="store_true")
    parser.add_argument("--pretty", action="store_true")
    return parser


def print_console_summary(result: dict[str, Any]) -> None:
    final = result["final"]
    print(f"Image: {result['image']}")
    print(f"Category: {result['category']}")
    print(f"Device: {result['device']}")
    print()
    print(f"Final: {final['label']}")
    fake = final.get("fake_probability")
    print(f"Fake probability: {'n/a' if fake is None else f'{fake:.3f}'}")
    print(f"Confidence: {final['confidence']}")
    print()
    print("Modules:")
    for name in result["modules_requested"]:
        module = result["modules"][name]
        if module["available"]:
            p_fake = module["fake_probability"]
            extractor = module.get("feature_extractor") or "n/a"
            print(f"- {name}: {module['label']}, p_fake={p_fake:.3f}, extractor={extractor}")
        else:
            print(f"- {name}: unavailable, status={module['status']}")
            for note in module.get("notes", [])[:2]:
                print(f"  {note}")
    print()
    print("Wrote:")
    print(f"{result['output_dir']}/result.json")
    print(f"{result['output_dir']}/summary.txt")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    modules = parse_modules(args.modules)
    result = run_inference(
        args.image,
        category=args.category,
        device_name=args.device,
        modules=modules,
        output_root=args.output_dir,
        shadow_mask_path=args.shadow_mask,
        object_mask_path=args.object_mask,
        auto_masks=args.auto_masks,
        line_extractor=args.line_extractor,
        save_features=args.save_features,
        save_debug_overlays=args.save_debug_overlays,
    )
    if args.json_only:
        print(json.dumps(result, indent=2 if args.pretty else None))
    else:
        print_console_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
