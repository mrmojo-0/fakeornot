from __future__ import annotations

from pathlib import Path

import torch

from geo_forensics.config import CHECKPOINTS
from geo_forensics.features.shadow_object_masks import extract_shadow_object_masks_local, extract_shadow_object_masks_ssisv2
from geo_forensics.io import relpath
from geo_forensics.labels import compute_confidence, threshold_label
from geo_forensics.modules.common import checkpoint_missing_result, load_state_dict_cpu, mps_retry_note
from geo_forensics.types import ModuleResult, unavailable_result
from geo_forensics.visualization.masks_overlay import save_masks_overlay
from geo_forensics.visualization.saliency import save_heatmap_overlay


def build_shadow_object_tensor(shadow_mask_path: Path, object_mask_path: Path, output_size: int = 256) -> torch.Tensor:
    from PIL import Image
    from torchvision import transforms

    shadow = Image.open(shadow_mask_path).convert("L").resize((output_size, output_size))
    obj = Image.open(object_mask_path).convert("L").resize((output_size, output_size))
    shadow_tensor = transforms.ToTensor()(shadow)
    object_tensor = transforms.ToTensor()(obj)
    return torch.cat([shadow_tensor, object_tensor], dim=0).unsqueeze(0).float()


def _load_object_shadow_model(category: str, device: torch.device) -> tuple[torch.nn.Module | None, Path, list[str]]:
    checkpoint = CHECKPOINTS["object_shadow"][category]
    if not checkpoint.exists():
        return None, checkpoint, checkpoint_missing_result(checkpoint, "object_shadow").notes

    import torch.nn as nn
    from torchvision.models import resnet50

    model = resnet50(weights=None)
    model.conv1 = nn.Conv2d(2, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
    model.fc = nn.Linear(in_features=2048, out_features=2, bias=True)
    return load_state_dict_cpu(model, checkpoint, device), checkpoint, []


def predict_object_shadow(
    image_path: Path,
    category: str,
    device: torch.device,
    shadow_mask_path: Path | None = None,
    object_mask_path: Path | None = None,
    auto_masks: str = "none",
    output_dir: Path | None = None,
    save_features: bool = False,
    save_debug_overlays: bool = False,
) -> ModuleResult:
    checkpoint = CHECKPOINTS["object_shadow"][category]
    notes: list[str] = []
    mask_meta: dict = {}

    if (shadow_mask_path is None or object_mask_path is None) and auto_masks == "ssisv2":
        shadow_mask_path, object_mask_path, meta = extract_shadow_object_masks_ssisv2(image_path, output_dir or Path("."))
        mask_meta = meta
        notes.append(meta.get("message", "Automatic object-shadow masks generated."))
        if shadow_mask_path is None or object_mask_path is None:
            return unavailable_result("missing_mask_extractor", relpath(checkpoint), [meta["message"]], feature_summary=meta)

    if shadow_mask_path is None or object_mask_path is None:
        return unavailable_result(
            "missing_masks",
            relpath(checkpoint),
            ["Object-shadow module requires --shadow-mask and --object-mask, or --auto-masks ssisv2."],
        )

    if not shadow_mask_path.exists() or not object_mask_path.exists():
        return unavailable_result(
            "missing_masks",
            relpath(checkpoint),
            [f"Mask file not found: {shadow_mask_path if not shadow_mask_path.exists() else object_mask_path}"],
        )

    overlay_paths: list[str] = []
    if output_dir is not None and save_debug_overlays:
        overlay_path = output_dir / "overlays" / "object_shadow_masks.png"
        save_masks_overlay(image_path, shadow_mask_path, object_mask_path, overlay_path)
        overlay_paths.append(relpath(overlay_path) or str(overlay_path))

    feature_extractor = mask_meta.get("extractor", "manual_masks")
    feature_summary = {
        "shadow_mask": relpath(shadow_mask_path),
        "object_mask": relpath(object_mask_path),
        "auto_masks": auto_masks,
        "mask_extractor": mask_meta.get("extractor", "manual"),
        "mask_quality": mask_meta.get("mask_quality"),
        "object_area_fraction": mask_meta.get("object_area_fraction"),
        "shadow_area_fraction": mask_meta.get("shadow_area_fraction"),
        "shadow_object_area_ratio": mask_meta.get("shadow_object_area_ratio"),
        "mask_meta": _relativize_mask_meta(mask_meta),
    }
    if mask_meta.get("mask_quality") == "low" and mask_meta.get("extractor") == "SSISv2" and output_dir is not None:
        fallback_shadow_path, fallback_object_path, fallback_meta = extract_shadow_object_masks_local(image_path, output_dir)
        shadow_mask_path = fallback_shadow_path
        object_mask_path = fallback_object_path
        notes.append("SSISv2 auto-mask quality was too low; used local OpenCV fallback masks instead.")
        mask_meta = {**mask_meta, "ssisv2_mask_quality": "low", **fallback_meta}
        feature_extractor = mask_meta.get("extractor", "opencv_grabcut_shadow_fallback")
        feature_summary = {
            "shadow_mask": relpath(shadow_mask_path),
            "object_mask": relpath(object_mask_path),
            "auto_masks": auto_masks,
            "mask_extractor": mask_meta.get("extractor", "manual"),
            "mask_quality": mask_meta.get("mask_quality"),
            "object_area_fraction": mask_meta.get("object_area_fraction"),
            "shadow_area_fraction": mask_meta.get("shadow_area_fraction"),
            "shadow_object_area_ratio": mask_meta.get("shadow_object_area_ratio"),
            "mask_meta": _relativize_mask_meta(mask_meta),
        }
        if output_dir is not None and save_debug_overlays:
            overlay_paths = []
            overlay_path = output_dir / "overlays" / "object_shadow_masks.png"
            save_masks_overlay(image_path, shadow_mask_path, object_mask_path, overlay_path)
            overlay_paths.append(relpath(overlay_path) or str(overlay_path))

    try:
        tensor = build_shadow_object_tensor(shadow_mask_path, object_mask_path)
    except Exception as exc:
        return unavailable_result("error", relpath(checkpoint), [str(exc)])
    if output_dir is not None and save_features:
        torch.save(tensor.detach().cpu(), output_dir / "features" / "object_shadow_tensor.pt")

    model, checkpoint_path, checkpoint_notes = _load_object_shadow_model(category, device)
    feature_summary["tensor_shape"] = list(tensor.shape)
    if model is None:
        return unavailable_result(
            "checkpoint_missing",
            relpath(checkpoint_path),
            checkpoint_notes + notes,
            feature_extractor,
            feature_summary,
            overlay_paths,
        )

    try:
        with torch.no_grad():
            logits = model(tensor.to(device).float())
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
            feature_extractor=feature_extractor,
            feature_summary=feature_summary,
            overlays=overlay_paths,
            notes=notes,
        )
    except Exception as exc:
        notes = [str(exc)]
        note = mps_retry_note(device)
        if note:
            notes.append(note)
        return unavailable_result("error", relpath(checkpoint_path), notes, feature_extractor, feature_summary, overlay_paths)


def _relativize_mask_meta(meta: dict) -> dict:
    output = {}
    for key, value in meta.items():
        if isinstance(value, str):
            path = Path(value)
            output[key] = relpath(path) or value if path.exists() else value
        else:
            output[key] = value
    return output


def resnet_gradcam(model: torch.nn.Module, tensor: torch.Tensor, device: torch.device, target_class: int = 1):
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def forward_hook(_module, _inputs, output):
        activations.append(output)
        output.register_hook(lambda grad: gradients.append(grad))

    try:
        layer = model.layer4[-1]
        handle_fwd = layer.register_forward_hook(forward_hook)
        model.zero_grad(set_to_none=True)
        x = tensor.to(device).float().detach().requires_grad_(True)
        logits = model(x)
        logits[0, target_class].backward()
        handle_fwd.remove()
        if not activations or not gradients:
            return None
        acts = activations[-1].detach()
        grads = gradients[-1].detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=1))[0]
        return cam.detach().cpu().numpy()
    except Exception:
        try:
            handle_fwd.remove()
        except Exception:
            pass
        return None
