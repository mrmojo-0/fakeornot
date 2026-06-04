from __future__ import annotations

from pathlib import Path

import torch

from geo_forensics.config import CHECKPOINTS, PROJECT_ROOT
from geo_forensics.io import relpath
from geo_forensics.labels import compute_confidence
from geo_forensics.modules.common import checkpoint_missing_result, import_from, load_state_dict_cpu, mps_retry_note
from geo_forensics.types import ModuleResult, unavailable_result


def _load_prequalifier_model(category: str, device: torch.device) -> tuple[torch.nn.Module | None, Path, list[str]]:
    checkpoint = CHECKPOINTS["prequalifier"][category]
    if not checkpoint.exists():
        return None, checkpoint, checkpoint_missing_result(checkpoint, "prequalifier").notes
    with import_from(PROJECT_ROOT / "prequalifier"):
        from prequalifier_model import Prequalifier

    model = Prequalifier()
    return load_state_dict_cpu(model, checkpoint, device), checkpoint, []


def _build_image_tensor(image_path: Path) -> torch.Tensor:
    from PIL import Image
    from torchvision import transforms

    image = Image.open(image_path).convert("RGB")
    transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return transform(image).unsqueeze(0).float()


def predict_prequalifier(
    image_path: Path,
    category: str,
    device: torch.device,
    output_dir: Path | None = None,
) -> ModuleResult:
    model, checkpoint_path, checkpoint_notes = _load_prequalifier_model(category, device)
    if model is None:
        return unavailable_result("checkpoint_missing", relpath(checkpoint_path), checkpoint_notes)
    try:
        image_tensor = _build_image_tensor(image_path)
        with torch.no_grad():
            logits = model(image_tensor.to(device))
            probs = torch.softmax(logits, dim=1)[0].detach().cpu()
        fake_probability = float(probs[1].item())
        real_probability = float(probs[0].item())
        label = "ai" if fake_probability >= 0.60 else "real" if fake_probability <= 0.35 else "uncertain"
        return ModuleResult(
            available=True,
            status="ok",
            checkpoint=relpath(checkpoint_path),
            score=fake_probability,
            fake_probability=fake_probability,
            real_probability=real_probability,
            label=label,
            confidence=compute_confidence(fake_probability),
            feature_extractor="image_baseline",
            feature_summary={"tensor_shape": list(image_tensor.shape)},
        )
    except Exception as exc:
        notes = [str(exc)]
        note = mps_retry_note(device)
        if note:
            notes.append(note)
        return unavailable_result("error", relpath(checkpoint_path), notes, "image_baseline")
