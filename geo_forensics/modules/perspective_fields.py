from __future__ import annotations

from pathlib import Path

import torch

from geo_forensics.config import CHECKPOINTS, PROJECT_ROOT
from geo_forensics.features.perspective_fields_adapter import PerspectiveFieldsUnavailable, extract_perspective_field_for_image
from geo_forensics.io import relpath
from geo_forensics.labels import compute_confidence, threshold_label
from geo_forensics.modules.common import checkpoint_missing_result, import_from, load_state_dict_cpu, mps_retry_note
from geo_forensics.types import ModuleResult, unavailable_result
from geo_forensics.visualization.saliency import save_heatmap_overlay
from geo_forensics.visualization.perspective_overlay import (
    save_gravity_overlay,
    save_latitude_heatmap,
    save_perspective_overlay,
)


def _load_fields_model(category: str, device: torch.device) -> tuple[torch.nn.Module | None, Path, list[str]]:
    checkpoint = CHECKPOINTS["perspective_fields"][category]
    if not checkpoint.exists():
        return None, checkpoint, checkpoint_missing_result(checkpoint, "perspective_fields").notes
    with import_from(PROJECT_ROOT / "perspective_fields"):
        from fields_model import FieldsClassifier

    model = FieldsClassifier()
    return load_state_dict_cpu(model, checkpoint, device), checkpoint, []


def predict_perspective_fields(
    image_path: Path,
    category: str,
    device: torch.device,
    output_dir: Path | None = None,
    save_features: bool = False,
    save_debug_overlays: bool = False,
) -> ModuleResult:
    checkpoint = CHECKPOINTS["perspective_fields"][category]
    model, checkpoint_path, checkpoint_notes = _load_fields_model(category, device)
    if model is None:
        return checkpoint_missing_result(checkpoint_path, "perspective_fields")

    try:
        field_tensor, feature_meta = extract_perspective_field_for_image(image_path, device=device)
    except PerspectiveFieldsUnavailable as exc:
        return unavailable_result("feature_extractor_missing", relpath(checkpoint), [str(exc)])
    except Exception as exc:
        return unavailable_result("error", relpath(checkpoint), [str(exc)])

    overlay_paths: list[str] = []
    if output_dir is not None:
        if save_debug_overlays:
            overlay_path = output_dir / "overlays" / "perspective_fields.png"
            save_perspective_overlay(field_tensor, overlay_path)
            overlay_paths.append(relpath(overlay_path) or str(overlay_path))
            latitude_path = output_dir / "overlays" / "perspective_latitude.png"
            save_latitude_heatmap(field_tensor, latitude_path)
            overlay_paths.append(relpath(latitude_path) or str(latitude_path))
            gravity_path = output_dir / "overlays" / "perspective_gravity.png"
            save_gravity_overlay(image_path, field_tensor, gravity_path)
            overlay_paths.append(relpath(gravity_path) or str(gravity_path))
        if save_features:
            torch.save(field_tensor.detach().cpu(), output_dir / "features" / "perspective_field.pt")

    try:
        with torch.no_grad():
            logits = model(field_tensor.to(device).float())
            probs = torch.softmax(logits, dim=1)[0].detach().cpu()
        fake_probability = float(probs[1].item())
        real_probability = float(probs[0].item())
        if output_dir is not None and save_debug_overlays:
            heatmap = resnet_gradcam(model.resnet, field_tensor, device)
            if heatmap is not None:
                gradcam_path = output_dir / "overlays" / "perspective_gradcam.png"
                save_heatmap_overlay(image_path, heatmap, gradcam_path)
                overlay_paths.append(relpath(gradcam_path) or str(gradcam_path))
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
            feature_summary={k: v for k, v in feature_meta.items() if k != "extractor"},
            overlays=overlay_paths,
        )
    except Exception as exc:
        notes = [str(exc)]
        note = mps_retry_note(device)
        if note:
            notes.append(note)
        return unavailable_result("error", relpath(checkpoint_path), notes, feature_meta.get("extractor"), feature_meta, overlay_paths)


def resnet_gradcam(resnet: torch.nn.Module, tensor: torch.Tensor, device: torch.device, target_class: int = 1):
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def forward_hook(_module, _inputs, output):
        activations.append(output)
        output.register_hook(lambda grad: gradients.append(grad))

    try:
        layer = resnet.layer4[-1]
        handle_fwd = layer.register_forward_hook(forward_hook)
        resnet.zero_grad(set_to_none=True)
        x = tensor.to(device).float().detach().requires_grad_(True)
        logits = resnet(x)
        logits[0, target_class].backward()
        handle_fwd.remove()
        if not activations or not gradients:
            return None
        acts = activations[-1].detach()
        grads = gradients[-1].detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=1))[0]
        cam = cam.detach().cpu().numpy()
        return cam
    except Exception:
        try:
            handle_fwd.remove()
        except Exception:
            pass
        return None
