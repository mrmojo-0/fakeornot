from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def normalize_map(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.size == 0:
        return array
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(array.min())
    hi = float(array.max())
    if hi <= lo + 1e-8:
        return np.zeros_like(array, dtype=np.float32)
    return ((array - lo) / (hi - lo)).astype(np.float32)


def heatmap_rgba(heatmap: np.ndarray, alpha_scale: float = 180.0) -> Image.Image:
    heatmap = normalize_map(heatmap)
    red = np.clip(4.0 * heatmap - 1.5, 0.0, 1.0)
    green = np.clip(1.8 - np.abs(4.0 * heatmap - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - 4.0 * heatmap, 0.0, 1.0)
    alpha = np.clip(heatmap * alpha_scale, 0.0, 255.0)
    rgba = np.stack([red, green, blue, alpha], axis=-1)
    return Image.fromarray((rgba * 255).astype("uint8"), mode="RGBA")


def save_heatmap_overlay(
    image_path: Path,
    heatmap: np.ndarray,
    output_path: Path,
    render_size: int = 768,
) -> None:
    base = Image.open(image_path).convert("RGBA").resize((render_size, render_size))
    overlay = heatmap_rgba(heatmap).resize((render_size, render_size), Image.Resampling.BILINEAR)
    base.alpha_composite(overlay)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    base.convert("RGB").save(output_path)


def save_line_saliency_overlay(
    image_path: Path,
    lines: np.ndarray,
    saliency: np.ndarray,
    output_path: Path,
    source_size: int = 256,
    render_size: int = 768,
) -> None:
    image = Image.open(image_path).convert("RGBA").resize((render_size, render_size))
    image.alpha_composite(Image.new("RGBA", image.size, (0, 0, 0, 62)))
    draw = ImageDraw.Draw(image, "RGBA")

    lines = np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    raw_saliency = np.nan_to_num(np.asarray(saliency, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if raw_saliency.size:
        lo = float(np.percentile(raw_saliency, 55))
        hi = float(np.percentile(raw_saliency, 98))
        if hi > lo + 1e-8:
            saliency = np.clip((raw_saliency - lo) / (hi - lo), 0.0, 1.0)
        else:
            saliency = normalize_map(raw_saliency)
    else:
        saliency = raw_saliency
    if lines.shape[0] != saliency.shape[0]:
        saliency = np.resize(saliency, lines.shape[0])

    order = np.argsort(saliency)
    scaled = lines * (render_size / source_size)
    base_width = max(2, render_size // 230)
    for idx in order:
        x1, y1, x2, y2 = scaled[idx]
        score = float(saliency[idx])
        if score <= 0.03:
            color = (190, 196, 204, 34)
            width = max(1, base_width - 1)
        else:
            red = 255
            green = int(210 - 185 * score)
            blue = int(42 - 30 * score)
            alpha = int(92 + 163 * score)
            color = (red, green, blue, alpha)
            width = base_width + int(score * max(2, render_size // 105))
        draw.line((x1, y1, x2, y2), fill=color, width=width)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output_path)
