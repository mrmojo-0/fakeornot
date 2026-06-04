from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


class PerspectiveFieldsUnavailable(RuntimeError):
    pass


def _prediction_value(predictions: dict[str, Any], candidates: tuple[str, ...]) -> Any:
    for key in candidates:
        if key in predictions:
            return predictions[key]
    raise KeyError(f"None of the expected keys are present: {candidates}. Found: {sorted(predictions.keys())}")


def _to_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    return torch.as_tensor(value)


def _resize_channel_tensor(tensor: torch.Tensor, output_size: int) -> torch.Tensor:
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim == 3 and tensor.shape[-1] in (1, 2, 3) and tensor.shape[0] not in (1, 2, 3):
        tensor = tensor.permute(2, 0, 1)
    tensor = tensor.float()
    if tensor.shape[-2:] != (output_size, output_size):
        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=(output_size, output_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
    return tensor


def extract_perspective_field_for_image(
    image_path: Path,
    device: torch.device,
    model_version: str = "Paramnet-360Cities-edina-centered",
    output_size: int = 256,
) -> tuple[torch.Tensor, dict[str, Any]]:
    try:
        import cv2
        from perspective2d import PerspectiveFields
    except Exception as exc:
        raise PerspectiveFieldsUnavailable(
            "PerspectiveFields package is not installed. Install with: "
            "pip install git+https://github.com/jinlinyi/PerspectiveFields.git"
        ) from exc

    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise PerspectiveFieldsUnavailable(f"Could not read image with OpenCV: {image_path}")

    try:
        pf_model = PerspectiveFields(model_version).eval()
        if hasattr(pf_model, "to"):
            pf_model = pf_model.to(device)
        predictions = pf_model.inference(img_bgr=img_bgr)
    except Exception as exc:
        hint = ""
        if device.type == "mps":
            hint = " Rerun with --device cpu if this is an unsupported MPS op."
        raise PerspectiveFieldsUnavailable(f"PerspectiveFields inference failed.{hint} {exc}") from exc

    if not isinstance(predictions, dict):
        raise PerspectiveFieldsUnavailable(f"PerspectiveFields returned {type(predictions)!r}, expected dict.")

    latitude = _to_tensor(
        _prediction_value(predictions, ("pred_latitude_original", "pred_latitude", "latitude", "latitude_map"))
    )
    gravity = _to_tensor(
        _prediction_value(predictions, ("pred_gravity_original", "pred_gravity", "gravity", "gravity_map"))
    )

    latitude = _resize_channel_tensor(latitude, output_size)
    if latitude.shape[0] != 1:
        latitude = latitude[:1]
    gravity = _resize_channel_tensor(gravity, output_size)
    if gravity.shape[0] < 2:
        raise PerspectiveFieldsUnavailable(f"Gravity tensor must have at least 2 channels, got {tuple(gravity.shape)}")
    gravity = gravity[:2]

    max_abs_latitude = float(latitude.abs().max().item()) if latitude.numel() else 0.0
    if max_abs_latitude > 3.5:
        latitude = latitude / 90.0
        latitude_scale = "degrees_div_90"
    else:
        latitude = latitude / (math.pi / 2.0)
        latitude_scale = "radians_div_pi_over_2"

    joined = torch.cat([latitude, gravity.float()], dim=0).unsqueeze(0).float()
    meta = {
        "extractor": f"PerspectiveFields:{model_version}",
        "prediction_keys": sorted(predictions.keys()),
        "tensor_shape": list(joined.shape),
        "latitude_scale": latitude_scale,
    }
    return joined, meta

