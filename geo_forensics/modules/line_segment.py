from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from geo_forensics.config import CHECKPOINTS, PROJECT_ROOT
from geo_forensics.features import deeplsd_lines, opencv_lsd_lines
from geo_forensics.io import relpath
from geo_forensics.labels import compute_confidence, threshold_label
from geo_forensics.modules.common import checkpoint_missing_result, import_from, load_state_dict_cpu, mps_retry_note
from geo_forensics.types import ModuleResult, unavailable_result
from geo_forensics.visualization.lines_overlay import save_line_mask, save_lines_overlay


def _load_line_model(category: str, device: torch.device) -> tuple[torch.nn.Module | None, Path, list[str]]:
    checkpoint = CHECKPOINTS["line_segment"][category]
    if not checkpoint.exists():
        return None, checkpoint, checkpoint_missing_result(checkpoint, "line_segment").notes

    with import_from(PROJECT_ROOT / "line_segment"):
        from lines_model import ClassificationPointNet

    model = ClassificationPointNet(num_classes=2, point_dimension=4)
    return load_state_dict_cpu(model, checkpoint, device), checkpoint, []


def extract_lines_for_image(
    image_path: Path,
    extractor: str = "auto",
    output_size: int = 256,
    number_of_lines: int = 250,
    seed: int = 123,
) -> tuple[torch.Tensor | None, dict[str, Any], np.ndarray]:
    try:
        import cv2
    except Exception as exc:
        raise opencv_lsd_lines.FeatureExtractorUnavailable("OpenCV is required for line extraction.") from exc

    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise opencv_lsd_lines.FeatureExtractorUnavailable(f"Could not read image: {image_path}")
    image_bgr = cv2.resize(image_bgr, (output_size, output_size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    notes: list[str] = []
    if extractor in ("auto", "deeplsd"):
        try:
            raw_lines, meta = deeplsd_lines.extract_lines(gray)
        except Exception as exc:
            if extractor == "deeplsd":
                raise
            notes.append(str(exc))
            raw_lines, meta = opencv_lsd_lines.extract_lines(gray)
    elif extractor == "opencv":
        raw_lines, meta = opencv_lsd_lines.extract_lines(gray)
    else:
        raise ValueError("line extractor must be one of: auto, deeplsd, opencv")

    raw_lines = np.asarray(raw_lines, dtype=np.float32).reshape(-1, 4)
    if raw_lines.size:
        finite_mask = np.isfinite(raw_lines).all(axis=1)
        raw_lines = raw_lines[finite_mask]
        raw_lines[:, [0, 2]] = np.clip(raw_lines[:, [0, 2]], 0, output_size - 1)
        raw_lines[:, [1, 3]] = np.clip(raw_lines[:, [1, 3]], 0, output_size - 1)
        lengths = np.linalg.norm(raw_lines[:, :2] - raw_lines[:, 2:], axis=1)
        raw_lines = raw_lines[lengths > 2.0]
        lengths = lengths[lengths > 2.0]
        if raw_lines.size:
            raw_lines = raw_lines[np.argsort(-lengths)]

    if raw_lines.shape[0] == 0:
        return None, {
            "extractor": meta.get("extractor", "unknown"),
            "num_lines_detected": 0,
            "num_lines_used": 0,
            "coordinate_scale": f"0_{output_size}",
            "notes": notes,
        }, raw_lines

    if raw_lines.shape[0] >= number_of_lines:
        used = raw_lines[:number_of_lines]
    else:
        rng = np.random.default_rng(seed)
        extra_indices = rng.choice(raw_lines.shape[0], number_of_lines - raw_lines.shape[0], replace=True)
        used = np.concatenate([raw_lines, raw_lines[extra_indices]], axis=0)

    tensor = torch.from_numpy(used.astype(np.float32)).unsqueeze(0)
    return tensor, {
        "extractor": meta.get("extractor", "unknown"),
        "num_lines_detected": int(raw_lines.shape[0]),
        "num_lines_used": int(used.shape[0]),
        "coordinate_scale": f"0_{output_size}",
        "notes": notes,
    }, used


def predict_line_segment(
    image_path: Path,
    category: str,
    device: torch.device,
    line_extractor: str = "auto",
    output_dir: Path | None = None,
    save_features: bool = False,
    save_debug_overlays: bool = False,
) -> ModuleResult:
    checkpoint = CHECKPOINTS["line_segment"][category]
    overlay_paths: list[str] = []
    try:
        line_tensor, feature_meta, used_lines = extract_lines_for_image(image_path, extractor=line_extractor)
        if output_dir is not None and used_lines is not None:
            if save_debug_overlays:
                overlay_path = output_dir / "overlays" / "lines.png"
                save_lines_overlay(image_path, used_lines, overlay_path)
                overlay_paths.append(relpath(overlay_path) or str(overlay_path))
                mask_path = output_dir / "overlays" / "line_mask.png"
                save_line_mask(used_lines, mask_path)
                overlay_paths.append(relpath(mask_path) or str(mask_path))
            if save_features and line_tensor is not None:
                np.save(output_dir / "features" / "lines.npy", used_lines)
    except Exception as exc:
        return unavailable_result(
            "feature_extractor_missing",
            relpath(checkpoint),
            [str(exc), "DeepLSD is optional; try --line-extractor opencv for the OpenCV LSD fallback."],
        )

    notes = feature_meta.pop("notes", [])
    if line_tensor is None:
        return unavailable_result(
            "no_features_detected",
            relpath(checkpoint),
            ["No valid line segments were detected."],
            feature_meta.get("extractor"),
            feature_meta,
            overlay_paths,
        )

    model, checkpoint_path, checkpoint_notes = _load_line_model(category, device)
    if model is None:
        result = unavailable_result(
            "checkpoint_missing",
            relpath(checkpoint_path),
            checkpoint_notes + notes,
            feature_meta.get("extractor"),
            feature_meta,
            overlay_paths,
        )
        return result

    try:
        tensor_for_model = line_tensor.to(device).float()
        with torch.no_grad():
            logits = model(tensor_for_model)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu()
        fake_probability = float(probs[1].item())
        real_probability = float(probs[0].item())
        return ModuleResult(
            available=True,
            status="ok",
            checkpoint=relpath(checkpoint_path),
            score=fake_probability,
            fake_probability=fake_probability,
            real_probability=real_probability,
            label=threshold_label(fake_probability),
            confidence=compute_confidence(fake_probability),
            feature_extractor=feature_meta.get("extractor"),
            feature_summary=feature_meta,
            overlays=overlay_paths,
            notes=notes,
        )
    except Exception as exc:
        note = mps_retry_note(device)
        notes = [str(exc)]
        if note:
            notes.append(note)
        return unavailable_result("error", relpath(checkpoint_path), notes, feature_meta.get("extractor"), feature_meta, overlay_paths)
