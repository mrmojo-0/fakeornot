from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from geo_forensics.config import DEFAULT_MODULES, MODULES, PROJECT_ROOT

PUBLIC_OVERLAY_FILENAMES = {"physical_geometry.png"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def relpath(path: str | Path | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    try:
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(p)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_modules(csv_value: str | None) -> list[str]:
    if not csv_value:
        return list(DEFAULT_MODULES)
    requested = [item.strip() for item in csv_value.split(",") if item.strip()]
    unknown = [item for item in requested if item not in MODULES]
    if unknown:
        raise ValueError(f"Unknown module(s): {', '.join(unknown)}. Valid modules: {', '.join(MODULES)}")
    return requested


def resolve_device(requested: str):
    import torch

    requested = requested.lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if requested == "mps":
        if not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available on this Mac. Rerun with --device cpu.")
        return torch.device("mps")

    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available. Rerun with --device cpu or --device auto.")
        return torch.device("cuda")

    if requested == "cpu":
        return torch.device("cpu")

    raise ValueError("Device must be one of: auto, cpu, mps, cuda")


def seed_everything(seed: int = 123) -> None:
    random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import cv2

        cv2.setRNGSeed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except Exception:
        pass


def prepare_output_dir(image_path: Path, output_root: Path, output_name: str | None = None) -> Path:
    out_dir = output_root / (output_name or image_path.stem)
    for child in (out_dir / "overlays", out_dir / "features"):
        if child.exists():
            shutil.rmtree(child)
    (out_dir / "overlays").mkdir(parents=True, exist_ok=True)
    (out_dir / "features").mkdir(parents=True, exist_ok=True)
    try:
        Image.open(image_path).convert("RGB").save(out_dir / "input.jpg", quality=95)
    except Exception:
        shutil.copy2(image_path, out_dir / "input.jpg")
    return out_dir


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def overlay_url(relative_path: str) -> str | None:
    if relative_path.startswith("outputs/"):
        return "/" + relative_path
    return None


def add_overlay_urls(result: dict[str, Any]) -> dict[str, Any]:
    for module in result.get("modules", {}).values():
        public_overlays = [
            overlay
            for overlay in module.get("overlays", [])
            if Path(str(overlay)).name in PUBLIC_OVERLAY_FILENAMES
        ]
        module["overlays"] = public_overlays
        urls = []
        for overlay in public_overlays:
            url = overlay_url(overlay)
            if url:
                urls.append(url)
        module["overlay_urls"] = urls
    return result


def write_summary(path: Path, result: dict[str, Any]) -> None:
    final = result["final"]
    user_verdict = final.get("user_verdict") or {}
    lines = [
        f"Image: {result['image']}",
        f"Category: {result['category']}",
        f"Device: {result['device']}",
        "",
        f"Verdict: {user_verdict.get('title', final['label'])}",
        f"Summary: {user_verdict.get('summary', 'n/a')}",
        "",
        f"Technical final: {final['label']}",
        f"Fake probability: {format_probability(final.get('fake_probability'))}",
        f"Confidence: {final['confidence']}",
        "",
        "Why fake:",
    ]
    for item in user_verdict.get("primary_reasons", []):
        lines.append(f"- {item}")
    if user_verdict.get("counter_evidence"):
        lines.extend(["", "Counter-evidence:"])
        for item in user_verdict.get("counter_evidence", []):
            lines.append(f"- {item}")
    lines.extend([
        "",
        "Modules:",
    ])
    for name, module in result["modules"].items():
        if name not in result["modules_requested"] and module["status"] == "not_requested":
            continue
        p = format_probability(module.get("fake_probability"))
        extractor = module.get("feature_extractor") or "n/a"
        if module.get("available"):
            lines.append(f"- {name}: {module['label']}, p_fake={p}, extractor={extractor}")
        else:
            lines.append(f"- {name}: unavailable, status={module['status']}")
    lines.extend(["", "Explanation:"])
    for item in final.get("explanation", []):
        lines.append(f"- {item}")
    lines.extend(["", "Wrote:", relpath(path.parent / "result.json") or "", relpath(path) or ""])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_probability(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}"
