from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def save_vanishing_point_overlay(
    image_path: Path,
    lines: np.ndarray,
    inlier_mask: np.ndarray,
    vanishing_point: tuple[float, float],
    output_path: Path,
    metrics: dict[str, Any],
    render_max: int = 1100,
) -> None:
    image = Image.open(image_path).convert("RGBA")
    width, height = image.size
    scale = min(1.0, render_max / max(width, height))
    render_size = (int(width * scale), int(height * scale))
    image = image.resize(render_size)
    dim = Image.new("RGBA", render_size, (0, 0, 0, 42))
    image.alpha_composite(dim)

    draw = ImageDraw.Draw(image, "RGBA")
    scaled_lines = np.asarray(lines, dtype=float).copy() * scale
    vp = (float(vanishing_point[0] * scale), float(vanishing_point[1] * scale))
    rw, rh = render_size
    line_width = max(2, int(max(render_size) / 320))

    lengths = np.linalg.norm(scaled_lines[:, :2] - scaled_lines[:, 2:], axis=1)
    inlier_indices = np.where(inlier_mask)[0]
    outlier_indices = np.where(~inlier_mask)[0]
    inlier_indices = inlier_indices[np.argsort(-lengths[inlier_indices])[:28]]
    outlier_indices = outlier_indices[np.argsort(-lengths[outlier_indices])[:28]]

    for idx in outlier_indices:
        line = scaled_lines[idx]
        x1, y1, x2, y2 = line
        draw.line((x1, y1, x2, y2), fill=(255, 115, 64, 245), width=max(4, line_width + 2))
        r = max(2, line_width)
        draw.ellipse((x1 - r, y1 - r, x1 + r, y1 + r), fill=(255, 196, 87, 230))
        draw.ellipse((x2 - r, y2 - r, x2 + r, y2 + r), fill=(255, 196, 87, 230))

    draw_vp = (
        float(metrics.get("fake_probability", 0.0)) < 0.62
        and float(metrics.get("weighted_inlier_ratio", 0.0)) >= 0.58
    )
    for idx in inlier_indices:
        line = scaled_lines[idx]
        x1, y1, x2, y2 = line
        if draw_vp:
            anchor = choose_anchor_toward_vp((x1, y1), (x2, y2), vp)
            ray = clipped_ray(anchor, vp, rw, rh)
            draw.line(ray, fill=(25, 118, 255, 240), width=max(4, line_width + 2))
        else:
            anchor = ((x1 + x2) / 2, (y1 + y2) / 2)
        draw.line((x1, y1, x2, y2), fill=(255, 255, 255, 215), width=max(2, line_width))
        r = max(3, line_width + 1)
        draw.ellipse((anchor[0] - r, anchor[1] - r, anchor[0] + r, anchor[1] + r), fill=(255, 255, 255, 240), outline=(25, 118, 255, 230), width=2)

    if draw_vp:
        vx, vy = vp
        dot = max(6, int(max(render_size) / 120))
        circle = max(28, int(max(render_size) * 0.035))
        draw.ellipse((vx - circle, vy - circle, vx + circle, vy + circle), outline=(255, 214, 10, 220), width=max(2, line_width))
        draw.ellipse((vx - dot, vy - dot, vx + dot, vy + dot), fill=(255, 214, 10, 245), outline=(0, 0, 0, 210), width=2)

    panel_lines = [
        "Линии комнаты",
        "синие: согласованы",
        "оранжевые: ломают сход",
        f"в одной точке: {metrics['weighted_inlier_ratio'] * 100:.0f}%",
        f"p(fake): {metrics['fake_probability']:.2f}",
    ]
    draw_panel(draw, panel_lines, rw, rh)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output_path)


def extend_line_to_rect(line: np.ndarray, width: int, height: int) -> tuple[float, float, float, float] | None:
    x1, y1, x2, y2 = [float(v) for v in line]
    dx = x2 - x1
    dy = y2 - y1
    points: list[tuple[float, float]] = []
    if abs(dx) > 1e-6:
        for x in (0.0, float(width - 1)):
            t = (x - x1) / dx
            y = y1 + t * dy
            if -1 <= y <= height:
                points.append((x, y))
    if abs(dy) > 1e-6:
        for y in (0.0, float(height - 1)):
            t = (y - y1) / dy
            x = x1 + t * dx
            if -1 <= x <= width:
                points.append((x, y))
    unique: list[tuple[float, float]] = []
    for point in points:
        if not any(abs(point[0] - other[0]) < 1 and abs(point[1] - other[1]) < 1 for other in unique):
            unique.append(point)
    if len(unique) < 2:
        return None
    p1, p2 = unique[0], unique[1]
    return p1[0], p1[1], p2[0], p2[1]


def choose_anchor_toward_vp(
    p1: tuple[float, float],
    p2: tuple[float, float],
    vp: tuple[float, float],
) -> tuple[float, float]:
    d1 = (p1[0] - vp[0]) ** 2 + (p1[1] - vp[1]) ** 2
    d2 = (p2[0] - vp[0]) ** 2 + (p2[1] - vp[1]) ** 2
    return p1 if d1 > d2 else p2


def clipped_ray(
    anchor: tuple[float, float],
    target: tuple[float, float],
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    ax, ay = anchor
    tx, ty = target
    dx = tx - ax
    dy = ty - ay
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return ax, ay, tx, ty
    candidates: list[tuple[float, float, float]] = []
    if abs(dx) > 1e-6:
        for x in (0.0, float(width - 1)):
            t = (x - ax) / dx
            y = ay + t * dy
            if t > 0 and 0 <= y <= height - 1:
                candidates.append((t, x, y))
    if abs(dy) > 1e-6:
        for y in (0.0, float(height - 1)):
            t = (y - ay) / dy
            x = ax + t * dx
            if t > 0 and 0 <= x <= width - 1:
                candidates.append((t, x, y))
    if 0 <= tx <= width - 1 and 0 <= ty <= height - 1:
        candidates.append((1.0, tx, ty))
    if not candidates:
        return ax, ay, tx, ty
    _t, cx, cy = min(candidates, key=lambda item: item[0])
    return ax, ay, cx, cy


def draw_panel(draw: ImageDraw.ImageDraw, lines: list[str], width: int, height: int) -> None:
    try:
        font = ImageFont.truetype("Arial.ttf", max(16, width // 48))
        title_font = ImageFont.truetype("Arial Bold.ttf", max(18, width // 40))
    except Exception:
        font = ImageFont.load_default()
        title_font = font
    padding = max(12, width // 80)
    line_height = max(20, width // 36)
    panel_width = max(220, width // 3)
    panel_height = padding * 2 + line_height * len(lines)
    x1 = padding
    y1 = max(padding, height - padding - panel_height)
    x2 = min(width - padding, x1 + panel_width)
    y2 = min(height - padding, y1 + panel_height)
    draw.rounded_rectangle((x1, y1, x2, y2), radius=8, fill=(0, 0, 0, 170), outline=(255, 255, 255, 90), width=1)
    y = y1 + padding
    for idx, text in enumerate(lines):
        draw.text((x1 + padding, y), text, font=title_font if idx == 0 else font, fill=(255, 255, 255, 240))
        y += line_height
