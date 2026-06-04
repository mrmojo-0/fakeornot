from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw


def save_lighting_overlays(
    image_path: Path,
    analysis: dict[str, Any],
    output_dir: Path,
    render_size: int = 768,
) -> list[Path]:
    image = Image.open(image_path).convert("RGBA").resize((render_size, render_size))
    source_mask = analysis["source_mask"].astype("uint8") * 255
    alignment = analysis["alignment_map"]
    vectors = analysis["vectors"]
    source_center = tuple(analysis["source_center"])
    source_bbox = tuple(analysis["source_bbox"])

    output_dir.mkdir(parents=True, exist_ok=True)
    source_path = output_dir / "lighting_source.png"
    vectors_path = output_dir / "lighting_vectors.png"
    alignment_path = output_dir / "lighting_alignment.png"

    _save_source_overlay(image, source_mask, source_center, source_bbox, source_path)
    _save_vectors_overlay(image, source_mask, source_center, vectors, vectors_path)
    _save_alignment_overlay(alignment, source_mask, alignment_path)
    return [source_path, vectors_path, alignment_path]


def _save_source_overlay(
    image: Image.Image,
    source_mask: np.ndarray,
    source_center: tuple[float, float],
    source_bbox: tuple[int, int, int, int],
    output_path: Path,
) -> None:
    overlay = image.copy()
    color = Image.new("RGBA", image.size, (255, 214, 10, 0))
    alpha = Image.fromarray((source_mask * 0.58).clip(0, 255).astype("uint8"))
    color.putalpha(alpha)
    overlay.alpha_composite(color)
    draw = ImageDraw.Draw(overlay, "RGBA")
    x, y = source_center
    x1, y1, x2, y2 = source_bbox
    draw.rectangle((x1, y1, x2, y2), outline=(255, 214, 10, 255), width=4)
    r = 10
    draw.ellipse((x - r, y - r, x + r, y + r), fill=(255, 61, 0, 255), outline=(255, 255, 255, 255), width=2)
    overlay.convert("RGB").save(output_path)


def _save_vectors_overlay(
    image: Image.Image,
    source_mask: np.ndarray,
    source_center: tuple[float, float],
    vectors: list[dict[str, float]],
    output_path: Path,
) -> None:
    overlay = image.copy()
    overlay.alpha_composite(Image.new("RGBA", image.size, (0, 0, 0, 58)))
    draw = ImageDraw.Draw(overlay, "RGBA")
    sx, sy = source_center
    draw.ellipse((sx - 11, sy - 11, sx + 11, sy + 11), fill=(255, 214, 10, 245), outline=(20, 20, 20, 255), width=2)
    for item in vectors:
        x = item["x"]
        y = item["y"]
        ex = item["expected_x"]
        ey = item["expected_y"]
        gx = item["gradient_x"]
        gy = item["gradient_y"]
        agreement = item["agreement"]
        expected_color = (46, 204, 113, 210)
        gradient_color = (255, 71, 87, 230) if agreement < 0 else (0, 229, 255, 230)
        _draw_arrow(draw, x, y, x + ex, y + ey, expected_color, width=2)
        _draw_arrow(draw, x, y, x + gx, y + gy, gradient_color, width=3)
    overlay.convert("RGB").save(output_path)


def _save_alignment_overlay(alignment: np.ndarray, source_mask: np.ndarray, output_path: Path) -> None:
    normalized = ((alignment + 1.0) / 2.0).clip(0, 1)
    red = ((1.0 - normalized) * 255).astype("uint8")
    green = (normalized * 220).astype("uint8")
    blue = np.full_like(red, 38, dtype="uint8")
    rgb = np.stack([red, green, blue], axis=-1)
    rgb[source_mask > 0] = np.array([255, 214, 10], dtype="uint8")
    rgb = cv2.GaussianBlur(rgb, (0, 0), 1.2)
    Image.fromarray(rgb).save(output_path)


def _draw_arrow(draw: ImageDraw.ImageDraw, x1: float, y1: float, x2: float, y2: float, fill: tuple[int, int, int, int], width: int) -> None:
    draw.line((x1, y1, x2, y2), fill=fill, width=width)
    dx = x2 - x1
    dy = y2 - y1
    length = max((dx * dx + dy * dy) ** 0.5, 1e-6)
    ux = dx / length
    uy = dy / length
    head = 7
    left = (x2 - ux * head - uy * head * 0.55, y2 - uy * head + ux * head * 0.55)
    right = (x2 - ux * head + uy * head * 0.55, y2 - uy * head - ux * head * 0.55)
    draw.polygon([(x2, y2), left, right], fill=fill)
