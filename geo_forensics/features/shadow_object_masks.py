from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SSIS_REPO_DIR = PROJECT_ROOT / "third_party" / "SSIS"
DEFAULT_SSIS_CONFIG_PATH = DEFAULT_SSIS_REPO_DIR / "configs" / "SSIS" / "MS_R_101_BiFPN_SSISv2_demo.yaml"
DEFAULT_SSIS_MODEL_PATH = (
    DEFAULT_SSIS_REPO_DIR
    / "tools"
    / "output"
    / "SSISv2_MS_R_101_bifpn_with_offset_class_maskiouv2_da_bl"
    / "model_ssisv2_final.pth"
)


def ssisv2_config_status() -> dict[str, Any]:
    repo_dir = Path(os.environ.get("SSIS_REPO_DIR", DEFAULT_SSIS_REPO_DIR)).expanduser()
    model_path = Path(os.environ.get("SSIS_MODEL_PATH", DEFAULT_SSIS_MODEL_PATH)).expanduser()
    config_path = Path(os.environ.get("SSIS_CONFIG_PATH", DEFAULT_SSIS_CONFIG_PATH)).expanduser()
    configured = repo_dir.exists() and model_path.exists() and config_path.exists()
    return {
        "configured": configured,
        "SSIS_REPO_DIR": str(repo_dir),
        "SSIS_MODEL_PATH": str(model_path),
        "SSIS_CONFIG_PATH": str(config_path),
        "repo_exists": repo_dir.exists(),
        "model_exists": model_path.exists(),
        "config_exists": config_path.exists(),
    }


def extract_shadow_object_masks_ssisv2(image_path: Path, output_dir: Path) -> tuple[Path | None, Path | None, dict[str, Any]]:
    status = ssisv2_config_status()
    if not status["configured"]:
        return None, None, {
            "status": "ssisv2_not_configured",
            "message": (
                "SSISv2 is not configured. Install third_party/SSIS and the "
                "model_ssisv2_final.pth checkpoint, or provide manual object/shadow masks."
            ),
            **status,
        }

    try:
        shadow_path, object_path, meta = run_ssisv2_mask_extraction(
            image_path=image_path,
            output_dir=output_dir,
            repo_dir=Path(status["SSIS_REPO_DIR"]),
            config_path=Path(status["SSIS_CONFIG_PATH"]),
            model_path=Path(status["SSIS_MODEL_PATH"]),
        )
        return shadow_path, object_path, {
            "status": "ssisv2_ok",
            "message": meta["message"],
            **status,
            **meta,
        }
    except Exception as exc:
        try:
            shadow_path, object_path, meta = extract_shadow_object_masks_local(image_path, output_dir)
            return shadow_path, object_path, {
                "status": "ssisv2_error_local_fallback",
                "message": f"SSISv2 failed ({exc}); used local OpenCV fallback masks.",
                **status,
                **meta,
            }
        except Exception as fallback_exc:
            return None, None, {
                "status": "ssisv2_error",
                "message": f"SSISv2 automatic mask extraction failed: {exc}; local fallback failed: {fallback_exc}",
                **status,
            }


def run_ssisv2_mask_extraction(
    image_path: Path,
    output_dir: Path,
    repo_dir: Path,
    config_path: Path,
    model_path: Path,
) -> tuple[Path, Path, dict[str, Any]]:
    try:
        import cv2
        import torch
    except Exception as exc:
        raise RuntimeError("OpenCV and PyTorch are required for SSISv2 mask extraction.") from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Could not read image for SSISv2: {image_path}")

    confidence_threshold = float(os.environ.get("SSIS_CONFIDENCE_THRESHOLD", "0.1"))
    object_class_id = int(os.environ.get("SSIS_OBJECT_CLASS_ID", "0"))
    shadow_class_id = int(os.environ.get("SSIS_SHADOW_CLASS_ID", "1"))

    predictor, ssis_device, deform_maskiou_enabled = _get_ssisv2_predictor(
        str(repo_dir),
        str(config_path),
        str(model_path),
        confidence_threshold,
    )
    with torch.no_grad():
        predictions = predictor(image)

    instances = _extract_instances(predictions)
    if instances is None or len(instances) == 0:
        raise RuntimeError("SSISv2 produced no object/shadow instances.")

    inst = instances.to("cpu")
    masks = inst.pred_masks.detach().cpu().numpy().astype(bool)
    classes = inst.pred_classes.detach().cpu().numpy().astype(int)
    scores = inst.scores.detach().cpu().numpy().astype(float)

    object_mask = masks[classes == object_class_id].any(axis=0)
    shadow_mask = masks[classes == shadow_class_id].any(axis=0)
    if not object_mask.any() or not shadow_mask.any():
        raise RuntimeError(
            "SSISv2 did not produce both object and shadow masks "
            f"(object pixels={int(object_mask.sum())}, shadow pixels={int(shadow_mask.sum())})."
        )

    object_area = float(object_mask.mean())
    shadow_area = float(shadow_mask.mean())
    quality_flags = []
    if object_area > 0.33:
        quality_flags.append("object_mask_too_large")
    if shadow_area < 0.015:
        quality_flags.append("shadow_mask_too_small")
    if object_area > 0 and shadow_area / object_area < 0.05:
        quality_flags.append("shadow_object_area_ratio_too_low")
    mask_quality = "low" if quality_flags else "usable"

    object_path = output_dir / "auto_object_mask.png"
    shadow_path = output_dir / "auto_shadow_mask.png"
    Image.fromarray((object_mask * 255).astype("uint8"), mode="L").save(object_path)
    Image.fromarray((shadow_mask * 255).astype("uint8"), mode="L").save(shadow_path)

    instance_summary = [
        {
            "class_id": int(class_id),
            "score": float(score),
            "area_fraction": float(mask.mean()),
        }
        for class_id, score, mask in zip(classes.tolist(), scores.tolist(), masks, strict=True)
    ]
    summary_path = output_dir / "auto_ssisv2_instances.json"
    summary_path.write_text(json.dumps(instance_summary, indent=2), encoding="utf-8")

    return shadow_path, object_path, {
        "extractor": "SSISv2",
        "message": (
            "SSISv2 generated object/shadow masks automatically."
            if deform_maskiou_enabled
            else "SSISv2 generated object/shadow masks automatically; deform-mask-iou scoring was disabled for CPU compatibility."
        ),
        "shadow_mask": str(shadow_path),
        "object_mask": str(object_path),
        "instances": str(summary_path),
        "num_instances": int(len(instances)),
        "object_instances": int((classes == object_class_id).sum()),
        "shadow_instances": int((classes == shadow_class_id).sum()),
        "object_area_fraction": object_area,
        "shadow_area_fraction": shadow_area,
        "shadow_object_area_ratio": float(shadow_area / object_area) if object_area else 0.0,
        "mask_quality": mask_quality,
        "quality_flags": quality_flags,
        "class_mapping": {"object": object_class_id, "shadow": shadow_class_id},
        "scores": [float(score) for score in scores.tolist()],
        "ssis_device": ssis_device,
        "deform_maskiou_enabled": deform_maskiou_enabled,
        "confidence_threshold": confidence_threshold,
    }


def _extract_instances(predictions: Any) -> Any:
    if isinstance(predictions, (list, tuple)):
        if not predictions:
            return None
        predictions = predictions[0]
    if isinstance(predictions, dict):
        return predictions.get("instances")
    return None


@lru_cache(maxsize=2)
def _get_ssisv2_predictor(
    repo_dir: str,
    config_path: str,
    model_path: str,
    confidence_threshold: float,
) -> tuple[Any, str, bool]:
    import torch

    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)

    from detectron2.engine.defaults import DefaultPredictor
    from adet.config import get_cfg
    import adet  # noqa: F401 - registers SSIS/AdelaiDet architectures.

    ssis_device = "cuda" if torch.cuda.is_available() else "cpu"
    deform_maskiou_enabled = ssis_device == "cuda"

    cfg = get_cfg()
    cfg.merge_from_file(config_path)
    cfg.defrost()
    cfg.MODEL.WEIGHTS = model_path
    cfg.MODEL.DEVICE = ssis_device
    cfg.DATASETS.TEST = ()
    cfg.MODEL.RETINANET.SCORE_THRESH_TEST = confidence_threshold
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = confidence_threshold
    cfg.MODEL.FCOS.INFERENCE_TH_TEST = confidence_threshold
    cfg.MODEL.MEInst.INFERENCE_TH_TEST = confidence_threshold
    cfg.MODEL.PANOPTIC_FPN.COMBINE.INSTANCES_CONFIDENCE_THRESH = confidence_threshold
    if not deform_maskiou_enabled:
        cfg.MODEL.CONDINST.MASK_HEAD.DEFORM_MASKIOU = False
    cfg.freeze()
    return DefaultPredictor(cfg), ssis_device, deform_maskiou_enabled


def extract_shadow_object_masks_local(image_path: Path, output_dir: Path) -> tuple[Path, Path, dict[str, Any]]:
    """Create best-effort object/shadow masks for local MVP inference.

    This is not SSISv2. It is a deterministic fallback so the object-shadow
    classifier can be exercised on Mac without a CUDA Detectron2/AdelaiDet stack.
    """

    try:
        import cv2
    except Exception as exc:
        raise RuntimeError("OpenCV is required for local object-shadow mask fallback.") from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    image = Image.open(image_path).convert("RGB")
    rgb = np.asarray(image)
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    object_mask = estimate_foreground_mask_grabcut(bgr)
    shadow_mask = estimate_shadow_mask(rgb, object_mask)

    object_path = output_dir / "auto_object_mask.png"
    shadow_path = output_dir / "auto_shadow_mask.png"
    Image.fromarray((object_mask * 255).astype("uint8"), mode="L").save(object_path)
    Image.fromarray((shadow_mask * 255).astype("uint8"), mode="L").save(shadow_path)

    return shadow_path, object_path, {
        "extractor": "opencv_grabcut_shadow_fallback",
        "message": "Used local OpenCV fallback masks for object-shadow geometry.",
        "object_mask": str(object_path),
        "shadow_mask": str(shadow_path),
        "mask_quality": "heuristic",
        "object_area_fraction": float(object_mask.mean()),
        "shadow_area_fraction": float(shadow_mask.mean()),
        "shadow_object_area_ratio": float(shadow_mask.mean() / object_mask.mean()) if object_mask.mean() else 0.0,
        "image_size": [int(w), int(h)],
    }


def estimate_foreground_mask_grabcut(bgr: np.ndarray) -> np.ndarray:
    import cv2

    h, w = bgr.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    margin_x = max(2, int(w * 0.05))
    margin_y = max(2, int(h * 0.06))
    rect = (margin_x, margin_y, max(2, w - 2 * margin_x), max(2, h - 2 * margin_y))
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        foreground = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype("uint8")
    except Exception:
        foreground = center_prior_mask(h, w)

    foreground = largest_components(foreground, keep=3)
    kernel = np.ones((max(3, min(h, w) // 90), max(3, min(h, w) // 90)), np.uint8)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel, iterations=2)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel, iterations=1)
    if foreground.mean() < 0.01 or foreground.mean() > 0.85:
        foreground = center_prior_mask(h, w)
    return foreground.astype("uint8")


def estimate_shadow_mask(rgb: np.ndarray, object_mask: np.ndarray) -> np.ndarray:
    import cv2

    h, w = object_mask.shape
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    luminance = lab[:, :, 0].astype(np.float32) / 255.0
    saturation = hsv[:, :, 1].astype(np.float32) / 255.0

    object_dilate_kernel = np.ones((max(5, min(h, w) // 28), max(5, min(h, w) // 28)), np.uint8)
    near_object = cv2.dilate(object_mask.astype("uint8"), object_dilate_kernel, iterations=2)
    near_object = np.where(near_object & (1 - object_mask), 1, 0).astype("uint8")

    dark_threshold = float(np.quantile(luminance, 0.32))
    shadow = ((luminance <= dark_threshold) & (saturation <= 0.72) & (near_object > 0)).astype("uint8")

    if shadow.mean() < 0.002:
        bbox = mask_bbox(object_mask)
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            candidate = np.zeros_like(object_mask)
            pad_x = int((x2 - x1 + 1) * 0.45)
            pad_y = int((y2 - y1 + 1) * 0.25)
            cx1 = max(0, x1 - pad_x)
            cx2 = min(w, x2 + pad_x)
            cy1 = min(h, y1 + int((y2 - y1 + 1) * 0.45))
            cy2 = min(h, y2 + pad_y)
            candidate[cy1:cy2, cx1:cx2] = 1
            fallback_threshold = float(np.quantile(luminance[candidate > 0], 0.45)) if np.any(candidate) else dark_threshold
            shadow = ((luminance <= fallback_threshold) & (candidate > 0) & (object_mask == 0)).astype("uint8")

    if shadow.mean() < 0.001:
        shadow = projected_contact_shadow(object_mask)

    kernel = np.ones((max(3, min(h, w) // 80), max(3, min(h, w) // 80)), np.uint8)
    shadow = cv2.morphologyEx(shadow.astype("uint8"), cv2.MORPH_CLOSE, kernel, iterations=2)
    shadow = cv2.morphologyEx(shadow, cv2.MORPH_OPEN, kernel, iterations=1)
    return shadow.astype("uint8")


def largest_components(mask: np.ndarray, keep: int = 3) -> np.ndarray:
    import cv2

    num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask.astype("uint8"), 8)
    if num_labels <= 1:
        return mask.astype("uint8")
    areas = [(idx, stats[idx, cv2.CC_STAT_AREA]) for idx in range(1, num_labels)]
    selected = {idx for idx, _area in sorted(areas, key=lambda item: item[1], reverse=True)[:keep]}
    return np.isin(labels, list(selected)).astype("uint8")


def center_prior_mask(h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype="uint8")
    y, x = np.ogrid[:h, :w]
    cx, cy = w * 0.5, h * 0.54
    rx, ry = w * 0.36, h * 0.38
    mask[((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0] = 1
    return mask


def projected_contact_shadow(object_mask: np.ndarray) -> np.ndarray:
    import cv2

    h, w = object_mask.shape
    bbox = mask_bbox(object_mask)
    shadow = np.zeros_like(object_mask)
    if bbox is None:
        return shadow
    x1, y1, x2, y2 = bbox
    width = x2 - x1 + 1
    height = y2 - y1 + 1
    points = np.array(
        [
            [max(0, x1 - int(0.35 * width)), min(h - 1, y2 - int(0.08 * height))],
            [min(w - 1, x2 + int(0.25 * width)), min(h - 1, y2 - int(0.05 * height))],
            [min(w - 1, x2 + int(0.45 * width)), min(h - 1, y2 + int(0.12 * height))],
            [max(0, x1 - int(0.15 * width)), min(h - 1, y2 + int(0.16 * height))],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(shadow, [points], 1)
    return np.where(shadow & (1 - object_mask), 1, 0).astype("uint8")


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
