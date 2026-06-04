from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _scaled_lines(lines: np.ndarray, source_size: int, render_size: int) -> np.ndarray:
    scaled = np.asarray(lines, dtype=float).reshape(-1, 4).copy()
    if scaled.size:
        scaled *= render_size / source_size
    return scaled


def save_lines_overlay(
    image_path: Path,
    lines: np.ndarray,
    output_path: Path,
    source_size: int = 256,
    render_size: int = 768,
) -> None:
    image = Image.open(image_path).convert("RGBA").resize((render_size, render_size))
    image.alpha_composite(Image.new("RGBA", image.size, (0, 0, 0, 56)))
    draw = ImageDraw.Draw(image, "RGBA")
    line_width = max(2, render_size // 180)
    scaled = _scaled_lines(lines, source_size, render_size)
    if scaled.size:
        for index, (x1, y1, x2, y2) in enumerate(scaled):
            color = (255, 38, 77, 235) if index < 80 else (255, 202, 40, 190)
            draw.line((x1, y1, x2, y2), fill=color, width=line_width)
            if index < 80:
                radius = max(2, render_size // 250)
                draw.ellipse((x1 - radius, y1 - radius, x1 + radius, y1 + radius), fill=(0, 229, 255, 220))
                draw.ellipse((x2 - radius, y2 - radius, x2 + radius, y2 + radius), fill=(0, 229, 255, 220))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output_path)


def save_line_mask(
    lines: np.ndarray,
    output_path: Path,
    source_size: int = 256,
    render_size: int = 768,
) -> None:
    mask = Image.new("L", (render_size, render_size), 0)
    draw = ImageDraw.Draw(mask)
    line_width = max(3, render_size // 120)
    scaled = _scaled_lines(lines, source_size, render_size)
    if lines.size:
        for x1, y1, x2, y2 in scaled:
            draw.line((x1, y1, x2, y2), fill=255, width=line_width)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mask.save(output_path)
