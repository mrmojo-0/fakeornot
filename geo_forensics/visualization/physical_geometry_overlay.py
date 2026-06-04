from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def save_physical_geometry_overlay(
    image_path: Path,
    room_lines: np.ndarray,
    room_inlier_mask: np.ndarray,
    light_shadow_lines: np.ndarray,
    output_path: Path,
    metrics: dict[str, Any],
    foreground_boxes: np.ndarray | None = None,
    analysis_roi_xyxy: list[int] | tuple[int, int, int, int] | np.ndarray | None = None,
    render_max: int = 1100,
) -> None:
    image = lift_shadows_for_review(Image.open(image_path).convert("RGB")).convert("RGBA")
    width, height = image.size
    scale = min(1.0, render_max / max(width, height))
    render_size = (int(width * scale), int(height * scale))
    image = image.resize(render_size)
    image.alpha_composite(Image.new("RGBA", render_size, (0, 0, 0, 18)))

    analysis_roi = scaled_analysis_roi(analysis_roi_xyxy, scale, render_size)
    if analysis_roi is not None:
        dim_outside_analysis_roi(image, analysis_roi)

    draw = ImageDraw.Draw(image, "RGBA")
    line_width = max(3, int(max(render_size) / 280))
    if analysis_roi is not None:
        draw_analysis_roi(draw, analysis_roi, line_width, render_size[0], render_size[1])
    room = np.asarray(room_lines, dtype=float).reshape(-1, 4) * scale if room_lines.size else np.zeros((0, 4))
    mask = np.asarray(room_inlier_mask, dtype=bool).reshape(-1) if room_inlier_mask.size else np.zeros(0, dtype=bool)
    light = np.asarray(light_shadow_lines, dtype=float).reshape(-1, 4) * scale if light_shadow_lines.size else np.zeros((0, 4))
    foreground = (
        np.asarray(foreground_boxes, dtype=float).reshape(-1, 4) * scale
        if foreground_boxes is not None and np.asarray(foreground_boxes).size
        else np.zeros((0, 4), dtype=float)
    )
    weighted_inlier_ratio = float(metrics.get("weighted_inlier_ratio", 0.0))
    context_only = bool(metrics.get("context_only", False))
    pre_annotated = bool(metrics.get("pre_annotated", False))
    natural_texture = bool(metrics.get("natural_texture", False))
    diagram_scene = bool(metrics.get("diagram_scene", False))
    physical_quality = str(metrics.get("physical_geometry_evidence_quality") or "")
    context_status = str(metrics.get("context_vp_status") or "")
    context_has_vp_colors = (
        context_only
        and physical_quality in {"room", "room_and_light"}
        and context_status in {"coherent", "partial_convergence", "weak_convergence"}
        and room.shape[0] >= 3
    )
    if context_has_vp_colors:
        context_mask = context_vp_inlier_mask(room, metrics, scale, render_size)
        if context_mask.size == room.shape[0]:
            mask = context_mask
        weighted_inlier_ratio = float(metrics.get("context_vp_weighted_agreement") or weighted_inlier_ratio)
    review_only = (context_only and not context_has_vp_colors) or physical_quality == "weak"
    show_extended_guides = analysis_roi is None and not review_only and not context_only
    guide_full_frame = (not review_only) and show_extended_guides and room.shape[0] >= 6 and weighted_inlier_ratio >= 0.70

    if show_extended_guides:
        for idx, line in enumerate(room):
            color = room_line_color(idx, mask, review_only)
            draw_extended_guide(
                draw,
                line,
                color,
                line_width,
                render_size[0],
                render_size[1],
                full_frame=guide_full_frame,
                occlusion_boxes=foreground,
            )
        for line in light:
            draw_extended_guide(
                draw,
                line,
                (0, 220, 220, 210),
                max(3, line_width - 1),
                render_size[0],
                render_size[1],
                full_frame=False,
                occlusion_boxes=foreground,
            )

    for idx, line in enumerate(room):
        color = room_line_color(idx, mask, review_only)
        draw_line_with_points(draw, line, color, line_width)

    for line in light:
        draw_line_with_points(draw, line, (0, 220, 220, 230), max(3, line_width - 1))

    context_inliers = int(metrics.get("context_vp_inlier_lines") or 0)
    if review_only or room.shape[0] == 0:
        prefix = "желтые: слабые линии комнаты" if physical_quality == "weak" and room.shape[0] else "желтые: линии комнаты"
        room_panel_lines = [f"{prefix} ({room.shape[0]})"]
        if room.shape[0] >= 3 and context_inliers:
            room_panel_lines.append(f"сходятся примерно: {context_inliers}/{room.shape[0]}")
    else:
        inlier_count = int(mask[: room.shape[0]].sum()) if mask.size else 0
        outlier_count = int(max(0, room.shape[0] - inlier_count))
        room_panel_lines = [
            f"синие: сходятся ({inlier_count})",
            f"оранжевые: выбиваются ({outlier_count})",
        ]
    status_line = perspective_status_text(
        room.shape[0],
        float(metrics.get("fake_probability", 0.5)),
        weighted_inlier_ratio,
        context_only=context_only,
        context_status=context_status if context_status else None,
        weak_geometry=physical_quality == "weak",
    )
    if physical_quality == "light_shadow" and room.shape[0] == 0 and light.shape[0] > 0:
        status_line = "свет/тень: сильные границы"

    panel = [
        "Что найдено",
        *room_panel_lines,
        f"голубые: свет/тень ({light.shape[0]})" if light.shape[0] else "голубые: свет/тень не найден",
        status_line,
    ]
    if analysis_roi is not None:
        panel.append("рамка = проверяемое фото")
    if pre_annotated:
        panel.append("цветная разметка: не используем")
    elif diagram_scene:
        panel.append("диаграмма/слайд: не используем")
    elif natural_texture:
        panel.append("волны/текстура: не используем")
    elif room.shape[0] < 3 and light.shape[0] == 0:
        panel.append("мало жестких линий")
    else:
        panel.append("точки = видимый участок линии")
    draw_panel(draw, panel, render_size[0], render_size[1])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output_path)


def room_line_color(idx: int, mask: np.ndarray, context_only: bool) -> tuple[int, int, int, int]:
    if context_only:
        return (255, 210, 64, 235)
    return (41, 121, 255, 235) if idx < mask.size and mask[idx] else (255, 116, 64, 235)


def context_vp_inlier_mask(
    room_lines: np.ndarray,
    metrics: dict[str, Any],
    scale: float,
    render_size: tuple[int, int],
) -> np.ndarray:
    vp = metrics.get("context_vp_xy")
    if not isinstance(vp, (list, tuple)) or len(vp) != 2 or room_lines.size == 0:
        return np.zeros(0, dtype=bool)
    try:
        vp_x = float(vp[0]) * scale
        vp_y = float(vp[1]) * scale
    except (TypeError, ValueError):
        return np.zeros(0, dtype=bool)
    diag = float(np.hypot(render_size[0], render_size[1]))
    threshold = max(18.0 * scale, 0.035 * diag)
    lines = np.asarray(room_lines, dtype=float).reshape(-1, 4)
    distances = np.asarray([point_to_line_distance((vp_x, vp_y), line) for line in lines], dtype=float)
    mask = distances <= threshold
    expected_count = int(metrics.get("context_vp_inlier_lines") or 0)
    if expected_count > 0 and int(mask.sum()) == 0:
        order = np.argsort(distances)
        mask[order[: min(expected_count, lines.shape[0])]] = True
    return mask


def point_to_line_distance(point: tuple[float, float], line: np.ndarray) -> float:
    px, py = point
    x1, y1, x2, y2 = [float(v) for v in line]
    dx = x2 - x1
    dy = y2 - y1
    denom = float(np.hypot(dx, dy))
    if denom < 1e-6:
        return float("inf")
    return abs(dy * px - dx * py + x2 * y1 - y2 * x1) / denom


def scaled_analysis_roi(
    analysis_roi_xyxy: list[int] | tuple[int, int, int, int] | np.ndarray | None,
    scale: float,
    render_size: tuple[int, int],
) -> tuple[float, float, float, float] | None:
    if analysis_roi_xyxy is None:
        return None
    values = np.asarray(analysis_roi_xyxy, dtype=float).reshape(-1)
    if values.size != 4:
        return None
    x1, y1, x2, y2 = [float(v) * scale for v in values.tolist()]
    width, height = render_size
    x1 = float(np.clip(x1, 0.0, width - 1))
    x2 = float(np.clip(x2, 0.0, width - 1))
    y1 = float(np.clip(y1, 0.0, height - 1))
    y2 = float(np.clip(y2, 0.0, height - 1))
    if x2 - x1 < 0.12 * width or y2 - y1 < 0.12 * height:
        return None
    if x1 <= 1.0 and y1 <= 1.0 and x2 >= width - 2.0 and y2 >= height - 2.0:
        return None
    return x1, y1, x2, y2


def dim_outside_analysis_roi(image: Image.Image, roi: tuple[float, float, float, float]) -> None:
    width, height = image.size
    x1, y1, x2, y2 = [int(round(v)) for v in roi]
    shade = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(shade, "RGBA")
    draw.rectangle((0, 0, width, y1), fill=(0, 0, 0, 92))
    draw.rectangle((0, y2, width, height), fill=(0, 0, 0, 92))
    draw.rectangle((0, y1, x1, y2), fill=(0, 0, 0, 92))
    draw.rectangle((x2, y1, width, y2), fill=(0, 0, 0, 92))
    image.alpha_composite(shade)


def draw_analysis_roi(
    draw: ImageDraw.ImageDraw,
    roi: tuple[float, float, float, float],
    line_width: int,
    image_width: int,
    image_height: int,
) -> None:
    x1, y1, x2, y2 = roi
    border_width = max(3, line_width)
    draw.rectangle((x1, y1, x2, y2), outline=(255, 210, 64, 235), width=border_width)
    draw.rectangle((x1 + border_width, y1 + border_width, x2 - border_width, y2 - border_width), outline=(0, 0, 0, 110), width=1)
    label = "Фото для анализа"
    try:
        font = ImageFont.truetype("Arial Bold.ttf", max(16, image_width // 58))
    except Exception:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), label, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    pad = max(7, image_width // 120)
    lx = min(max(8, x1 + pad), image_width - text_w - 2 * pad - 8)
    ly = y1 + pad
    if ly + text_h + 2 * pad > image_height - 8:
        ly = max(8, y1 - text_h - 2 * pad - 6)
    draw.rounded_rectangle(
        (lx, ly, lx + text_w + 2 * pad, ly + text_h + 2 * pad),
        radius=6,
        fill=(0, 0, 0, 175),
        outline=(255, 210, 64, 210),
        width=1,
    )
    draw.text((lx + pad, ly + pad), label, font=font, fill=(255, 245, 210, 245))


def perspective_status_text(
    room_line_count: int,
    fake_probability: float,
    weighted_inlier_ratio: float,
    context_only: bool = False,
    context_status: str | None = None,
    weak_geometry: bool = False,
) -> str:
    if weak_geometry:
        return "перспектива: слабый обзор, не вердикт"
    if context_only:
        if context_status == "coherent":
            return "перспектива: линии согласованы"
        if context_status == "partial_convergence":
            return "перспектива: часть линий спорит"
        if context_status == "weak_convergence":
            return "перспектива: сход нарушен"
        if room_line_count >= 3:
            return "перспектива: обзор, не вердикт"
        return "перспектива: не проверена"
    if room_line_count < 4:
        if room_line_count >= 3:
            return f"перспектива: мало линий ({room_line_count}/4)"
        return "перспектива: не проверена"
    percent = f"{weighted_inlier_ratio * 100:.0f}%"
    if fake_probability >= 0.70:
        return f"перспектива: нарушена ({percent})"
    if fake_probability <= 0.45:
        return f"перспектива: согласована ({percent})"
    return f"перспектива: слабый сигнал ({percent})"


def lift_shadows_for_review(image: Image.Image) -> Image.Image:
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    luminance = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    shadow_weight = np.clip((0.82 - luminance) / 0.82, 0.0, 1.0)[:, :, None]
    lifted = np.power(np.clip(rgb, 0.0, 1.0), 0.44)
    enhanced = rgb * (1.0 - 0.70 * shadow_weight) + lifted * (0.70 * shadow_weight)
    mean = enhanced.mean(axis=2, keepdims=True)
    enhanced = np.clip(mean + (enhanced - mean) * 1.08, 0.0, 1.0)
    enhanced = np.clip(enhanced * 255.0, 0, 255).astype("uint8")
    return Image.fromarray(enhanced, mode="RGB")


def draw_extended_guide(
    draw: ImageDraw.ImageDraw,
    line: np.ndarray,
    color: tuple[int, int, int, int],
    width: int,
    image_width: int,
    image_height: int,
    full_frame: bool,
    occlusion_boxes: np.ndarray,
) -> None:
    clipped = clip_infinite_line_to_rect(line, image_width, image_height) if full_frame else extend_segment_to_rect(line, image_width, image_height)
    if clipped is None:
        return
    guide_width = max(2, width - 1)
    dash_length = max(12.0, 0.018 * max(image_width, image_height))
    gap_length = max(9.0, 0.013 * max(image_width, image_height))
    min_segment_length = max(18.0, 0.025 * max(image_width, image_height))
    for visible in split_segment_outside_boxes(np.asarray(clipped, dtype=float), occlusion_boxes, min_segment_length):
        x1, y1, x2, y2 = visible
        draw_dashed_line(
            draw,
            (x1, y1, x2, y2),
            fill=(255, 255, 255, 34),
            width=guide_width + 3,
            dash_length=dash_length,
            gap_length=gap_length,
        )
        draw_dashed_line(
            draw,
            (x1, y1, x2, y2),
            fill=(0, 0, 0, 72),
            width=guide_width + 1,
            dash_length=dash_length,
            gap_length=gap_length,
        )
        draw_dashed_line(
            draw,
            (x1, y1, x2, y2),
            fill=color[:3] + (70 if full_frame else 46,),
            width=guide_width,
            dash_length=dash_length,
            gap_length=gap_length,
        )


def draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    line: tuple[float, float, float, float],
    fill: tuple[int, int, int, int],
    width: int,
    dash_length: float,
    gap_length: float,
) -> None:
    x1, y1, x2, y2 = line
    dx = x2 - x1
    dy = y2 - y1
    length = float(np.hypot(dx, dy))
    if length < 1e-6:
        return
    ux = dx / length
    uy = dy / length
    step = dash_length + gap_length
    distance = 0.0
    while distance < length:
        end_distance = min(distance + dash_length, length)
        sx = x1 + ux * distance
        sy = y1 + uy * distance
        ex = x1 + ux * end_distance
        ey = y1 + uy * end_distance
        draw.line((sx, sy, ex, ey), fill=fill, width=width)
        distance += step


def extend_segment_to_rect(
    line: np.ndarray,
    width: int,
    height: int,
    factor: float = 1.75,
) -> tuple[float, float, float, float] | None:
    x1, y1, x2, y2 = [float(v) for v in line]
    dx = x2 - x1
    dy = y2 - y1
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return None
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    half_dx = 0.5 * dx * factor
    half_dy = 0.5 * dy * factor
    segment = np.asarray([cx - half_dx, cy - half_dy, cx + half_dx, cy + half_dy], dtype=float)
    return clip_segment_to_rect(segment, width, height)


def clip_segment_to_rect(
    line: np.ndarray,
    width: int,
    height: int,
) -> tuple[float, float, float, float] | None:
    x1, y1, x2, y2 = [float(v) for v in line]
    dx = x2 - x1
    dy = y2 - y1
    t0 = 0.0
    t1 = 1.0
    for p, q in ((-dx, x1), (dx, width - 1 - x1), (-dy, y1), (dy, height - 1 - y1)):
        if abs(p) < 1e-9:
            if q < 0:
                return None
            continue
        r = q / p
        if p < 0:
            if r > t1:
                return None
            t0 = max(t0, r)
        else:
            if r < t0:
                return None
            t1 = min(t1, r)
    if t1 <= t0:
        return None
    return x1 + dx * t0, y1 + dy * t0, x1 + dx * t1, y1 + dy * t1


def split_segment_outside_boxes(
    line: np.ndarray,
    boxes: np.ndarray,
    min_length: float,
) -> list[tuple[float, float, float, float]]:
    x1, y1, x2, y2 = [float(v) for v in line]
    dx = x2 - x1
    dy = y2 - y1
    length = float(np.hypot(dx, dy))
    if length < min_length:
        return []
    if boxes.size == 0:
        return [(x1, y1, x2, y2)]

    covered: list[tuple[float, float]] = []
    for box in np.asarray(boxes, dtype=float).reshape(-1, 4):
        padded = pad_box(tuple(float(v) for v in box), padding=max(5.0, min_length * 0.12))
        interval = line_box_interval((x1, y1, x2, y2), padded)
        if interval is not None:
            covered.append(interval)
    if not covered:
        return [(x1, y1, x2, y2)]

    visible = subtract_intervals([(0.0, 1.0)], merge_intervals(covered))
    segments: list[tuple[float, float, float, float]] = []
    for start, end in visible:
        if (end - start) * length < min_length:
            continue
        sx = x1 + dx * start
        sy = y1 + dy * start
        ex = x1 + dx * end
        ey = y1 + dy * end
        segments.append((sx, sy, ex, ey))
    return segments


def pad_box(box: tuple[float, float, float, float], padding: float) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    return x1 - padding, y1 - padding, x2 + padding, y2 + padding


def line_box_interval(
    line: tuple[float, float, float, float],
    box: tuple[float, float, float, float],
) -> tuple[float, float] | None:
    x1, y1, x2, y2 = line
    bx1, by1, bx2, by2 = box
    dx = x2 - x1
    dy = y2 - y1
    t0 = 0.0
    t1 = 1.0
    for p, q in ((-dx, x1 - bx1), (dx, bx2 - x1), (-dy, y1 - by1), (dy, by2 - y1)):
        if abs(p) < 1e-9:
            if q < 0:
                return None
            continue
        r = q / p
        if p < 0:
            if r > t1:
                return None
            t0 = max(t0, r)
        else:
            if r < t0:
                return None
            t1 = min(t1, r)
    if t1 <= t0:
        return None
    return max(0.0, t0), min(1.0, t1)


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        start = max(0.0, start)
        end = min(1.0, end)
        if end <= start:
            continue
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def subtract_intervals(
    bases: list[tuple[float, float]],
    covered: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    visible = bases
    for c_start, c_end in covered:
        next_visible: list[tuple[float, float]] = []
        for start, end in visible:
            if c_end <= start or c_start >= end:
                next_visible.append((start, end))
                continue
            if c_start > start:
                next_visible.append((start, min(c_start, end)))
            if c_end < end:
                next_visible.append((max(c_end, start), end))
        visible = next_visible
        if not visible:
            break
    return visible


def clip_infinite_line_to_rect(
    line: np.ndarray,
    width: int,
    height: int,
) -> tuple[float, float, float, float] | None:
    x1, y1, x2, y2 = [float(v) for v in line]
    dx = x2 - x1
    dy = y2 - y1
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return None

    points: list[tuple[float, float, float]] = []
    if abs(dx) > 1e-6:
        for x in (0.0, float(width - 1)):
            t = (x - x1) / dx
            y = y1 + t * dy
            if -1e-3 <= y <= height - 1 + 1e-3:
                points.append((t, x, float(np.clip(y, 0, height - 1))))
    if abs(dy) > 1e-6:
        for y in (0.0, float(height - 1)):
            t = (y - y1) / dy
            x = x1 + t * dx
            if -1e-3 <= x <= width - 1 + 1e-3:
                points.append((t, float(np.clip(x, 0, width - 1)), y))

    unique: list[tuple[float, float, float]] = []
    for point in points:
        if any(abs(point[1] - other[1]) < 0.5 and abs(point[2] - other[2]) < 0.5 for other in unique):
            continue
        unique.append(point)
    if len(unique) < 2:
        return None

    unique = sorted(unique, key=lambda item: item[0])
    start = unique[0]
    end = unique[-1]
    return start[1], start[2], end[1], end[2]


def draw_line_with_points(
    draw: ImageDraw.ImageDraw,
    line: np.ndarray,
    color: tuple[int, int, int, int],
    width: int,
) -> None:
    x1, y1, x2, y2 = [float(v) for v in line]
    halo_width = width + max(4, width)
    draw.line((x1, y1, x2, y2), fill=(255, 255, 255, 64), width=halo_width + max(10, width * 3))
    draw.line((x1, y1, x2, y2), fill=color[:3] + (72,), width=halo_width + max(6, width * 2))
    draw.line((x1, y1, x2, y2), fill=(0, 0, 0, 180), width=halo_width)
    draw.line((x1, y1, x2, y2), fill=(255, 255, 255, 120), width=max(width + 2, halo_width - 3))
    draw.line((x1, y1, x2, y2), fill=color, width=width)
    radius = max(4, width + 1)
    endpoint_color = (255, 255, 255, 238)
    outline = color
    draw.ellipse((x1 - radius - 2, y1 - radius - 2, x1 + radius + 2, y1 + radius + 2), fill=(0, 0, 0, 155))
    draw.ellipse((x2 - radius - 2, y2 - radius - 2, x2 + radius + 2, y2 + radius + 2), fill=(0, 0, 0, 155))
    draw.ellipse((x1 - radius, y1 - radius, x1 + radius, y1 + radius), fill=endpoint_color, outline=outline, width=2)
    draw.ellipse((x2 - radius, y2 - radius, x2 + radius, y2 + radius), fill=endpoint_color, outline=outline, width=2)


def draw_line_tag(
    draw: ImageDraw.ImageDraw,
    line: np.ndarray,
    label: str,
    color: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
) -> None:
    try:
        font = ImageFont.truetype("Arial Bold.ttf", max(15, image_width // 62))
    except Exception:
        font = ImageFont.load_default()
    x1, y1, x2, y2 = [float(v) for v in line]
    mx = 0.5 * (x1 + x2)
    my = 0.5 * (y1 + y2)
    dx = x2 - x1
    dy = y2 - y1
    length = float(np.hypot(dx, dy))
    if length > 1e-6:
        nx = -dy / length
        ny = dx / length
    else:
        nx, ny = 0.0, -1.0
    pad = max(7, image_width // 130)
    bbox = draw.textbbox((0, 0), label, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    tx = mx + nx * (pad * 2.0) - 0.5 * text_w
    ty = my + ny * (pad * 2.0) - 0.5 * text_h
    tx = float(np.clip(tx, pad, max(pad, image_width - text_w - 2 * pad)))
    ty = float(np.clip(ty, pad, max(pad, image_height - text_h - 2 * pad)))
    rect = (tx - pad, ty - pad, tx + text_w + pad, ty + text_h + pad)
    draw.rounded_rectangle(rect, radius=6, fill=(0, 0, 0, 178), outline=color[:3] + (220,), width=2)
    draw.text((tx, ty), label, font=font, fill=(255, 255, 255, 245))


def draw_panel(draw: ImageDraw.ImageDraw, lines: list[str], width: int, height: int) -> None:
    try:
        font = ImageFont.truetype("Arial.ttf", max(16, width // 50))
        title_font = ImageFont.truetype("Arial Bold.ttf", max(18, width // 42))
    except Exception:
        font = ImageFont.load_default()
        title_font = font
    padding = max(12, width // 82)
    panel_width = min(width - 2 * padding, max(260, int(width * 0.44)))
    text_width = max(120, panel_width - 2 * padding)
    wrapped: list[tuple[str, ImageFont.ImageFont, int]] = []
    for idx, text in enumerate(lines):
        item_font = title_font if idx == 0 else font
        for part in wrap_panel_text(draw, text, item_font, text_width):
            bbox = draw.textbbox((0, 0), part or " ", font=item_font)
            wrapped.append((part, item_font, max(20, bbox[3] - bbox[1] + 7)))
    panel_height = padding * 2 + sum(item[2] for item in wrapped)
    x1 = padding
    y1 = max(padding, height - padding - panel_height)
    x2 = min(width - padding, x1 + panel_width)
    y2 = min(height - padding, y1 + panel_height)
    draw.rounded_rectangle((x1, y1, x2, y2), radius=8, fill=(0, 0, 0, 170), outline=(255, 255, 255, 90), width=1)
    y = y1 + padding
    for text, item_font, line_height in wrapped:
        draw.text((x1 + padding, y), text, font=item_font, fill=(255, 255, 255, 240))
        y += line_height


def wrap_panel_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    words = text.split(" ")
    if not words:
        return [text]
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if bbox[2] - bbox[0] <= max_width:
            current = candidate
            continue
        lines.append(current)
        current = word
    lines.append(current)
    return lines
