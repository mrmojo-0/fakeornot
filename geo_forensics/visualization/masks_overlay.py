from __future__ import annotations

from pathlib import Path

from PIL import Image


def save_masks_overlay(image_path: Path, shadow_mask_path: Path, object_mask_path: Path, output_path: Path, size: int = 256) -> None:
    original = Image.open(image_path).convert("RGB").resize((size, size))
    shadow = Image.open(shadow_mask_path).convert("L").resize((size, size))
    obj = Image.open(object_mask_path).convert("L").resize((size, size))

    shadow_rgb = Image.merge("RGB", (shadow, Image.new("L", shadow.size), Image.new("L", shadow.size)))
    object_rgb = Image.merge("RGB", (Image.new("L", obj.size), obj, Image.new("L", obj.size)))
    combined = Image.blend(original, shadow_rgb, 0.35)
    combined = Image.blend(combined, object_rgb, 0.35)

    canvas = Image.new("RGB", (size * 4, size), "white")
    for index, item in enumerate((original, shadow_rgb, object_rgb, combined)):
        canvas.paste(item, (index * size, 0))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)

