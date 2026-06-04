#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter


OUT_DIR = Path("samples/vanishing_point_decision")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cases = [
        make_coherent_corridor(),
        make_inconsistent_corridor(),
        make_context_coherent_room(),
        make_context_divergent_room(),
    ]
    (OUT_DIR / "manifest.json").write_text(json.dumps({"cases": cases}, indent=2) + "\n", encoding="utf-8")
    print(f"Created {len(cases)} vanishing-point decision image(s) in {OUT_DIR}")
    return 0


def make_coherent_corridor() -> dict:
    path = OUT_DIR / "coherent_corridor.png"
    img = corridor_base()
    draw = ImageDraw.Draw(img)
    vp = (455, 240)
    depth_lines = [
        (0, 120, *vp),
        (900, 118, *vp),
        (0, 390, *vp),
        (900, 390, *vp),
        (120, 650, *vp),
        (280, 650, *vp),
        (450, 650, *vp),
        (620, 650, *vp),
        (780, 650, *vp),
        (0, 210, *vp),
        (900, 210, *vp),
    ]
    draw_scene_lines(draw, depth_lines)
    draw_architecture_frames(draw)
    img = img.filter(ImageFilter.GaussianBlur(0.12))
    img.save(path)
    return {
        "name": "coherent_corridor",
        "image": str(path),
        "expected": "real_geometry",
        "min_vp_lines": 6,
        "min_display_lines": 5,
        "min_weighted_inlier_ratio": 0.88,
        "min_inlier_ratio": 0.80,
        "max_fake_probability": 0.30,
    }


def make_inconsistent_corridor() -> dict:
    path = OUT_DIR / "inconsistent_corridor.png"
    img = corridor_base()
    draw = ImageDraw.Draw(img)
    # Each surface family points toward a different place, which should not
    # pass as one coherent corridor perspective.
    depth_lines = [
        (0, 120, 370, 235),
        (900, 118, 540, 255),
        (0, 390, 500, 245),
        (900, 390, 405, 220),
        (120, 650, 390, 260),
        (280, 650, 530, 230),
        (450, 650, 455, 280),
        (620, 650, 360, 210),
        (780, 650, 590, 280),
        (0, 210, 490, 240),
        (900, 210, 380, 250),
    ]
    draw_scene_lines(draw, depth_lines)
    draw_architecture_frames(draw)
    img = img.filter(ImageFilter.GaussianBlur(0.12))
    img.save(path)
    return {
        "name": "inconsistent_corridor",
        "image": str(path),
        "expected": "fake_geometry",
        "min_vp_lines": 6,
        "min_display_lines": 5,
        "max_weighted_inlier_ratio": 0.72,
        "min_fake_probability": 0.70,
    }


def make_context_coherent_room() -> dict:
    path = OUT_DIR / "context_coherent_room.png"
    img = sparse_room_base()
    draw = ImageDraw.Draw(img)
    # Only a few upper-room lines are present, so strict VP should not be
    # counted, but the context diagnostic should see that they are coherent.
    lines = [
        (0, 80, 600, 170),
        (0, 250, 520, 140),
        (900, 80, 340, 170),
        (900, 240, 420, 130),
    ]
    draw_scene_lines(draw, lines)
    img = img.filter(ImageFilter.GaussianBlur(0.12))
    img.save(path)
    return {
        "name": "context_coherent_room",
        "image": str(path),
        "expected": "context_real_geometry",
        "expected_status": "insufficient_structural_geometry",
        "expected_context_vp_status": "coherent",
        "min_context_room_lines": 4,
        "min_context_inlier_lines": 4,
        "max_context_fake_probability": 0.30,
    }


def make_context_divergent_room() -> dict:
    path = OUT_DIR / "context_divergent_room.png"
    img = sparse_room_base()
    draw = ImageDraw.Draw(img)
    # Four long room-like lines are visible, but their implied intersections do
    # not collapse to one stable point. This should become a weak AI/fake cue,
    # not a strict VP decision.
    lines = [
        (0, 95, 430, 210),
        (0, 235, 620, 115),
        (900, 80, 480, 250),
        (900, 260, 350, 145),
    ]
    draw_scene_lines(draw, lines)
    img = img.filter(ImageFilter.GaussianBlur(0.12))
    img.save(path)
    return {
        "name": "context_divergent_room",
        "image": str(path),
        "expected": "context_fake_geometry",
        "expected_status": "insufficient_structural_geometry",
        "expected_context_vp_status": "weak_convergence",
        "min_context_room_lines": 4,
        "min_context_outlier_lines": 2,
        "min_context_fake_probability": 0.55,
    }


def corridor_base() -> Image.Image:
    img = Image.new("RGB", (900, 650), (226, 222, 214))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 160), fill=(218, 214, 204))
    draw.rectangle((0, 390, 900, 650), fill=(185, 178, 164))
    draw.rectangle((0, 160, 900, 390), fill=(224, 219, 208))
    return img


def sparse_room_base() -> Image.Image:
    img = Image.new("RGB", (900, 650), (224, 220, 210))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 380), fill=(218, 213, 203))
    draw.rectangle((0, 380, 900, 650), fill=(190, 183, 170))
    return img


def draw_scene_lines(draw: ImageDraw.ImageDraw, lines: list[tuple[int, int, int, int]]) -> None:
    for line in lines:
        draw.line(line, fill=(60, 58, 54), width=5)


def draw_architecture_frames(draw: ImageDraw.ImageDraw) -> None:
    # Door/window frames are valid visible room lines, but should not dominate
    # the single vanishing-point fit.
    draw.rectangle((80, 185, 190, 390), outline=(70, 78, 86), width=5)
    draw.rectangle((710, 180, 825, 390), outline=(70, 78, 86), width=5)
    draw.rectangle((340, 170, 565, 330), outline=(64, 72, 88), width=4)


if __name__ == "__main__":
    raise SystemExit(main())
