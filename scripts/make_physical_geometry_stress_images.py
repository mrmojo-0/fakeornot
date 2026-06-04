#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter


OUT_DIR = Path("samples/geometry_stress")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cases = [
        make_clean_room(),
        make_portrait_clutter(),
        make_dark_portrait_room(),
        make_bed_wrinkles(),
        make_bedside_clutter_portrait_no_room_geometry(),
        make_shadow_blocks(),
        make_window_shadow_room(),
        make_sun_patch_surface(),
        make_shadow_only_surface(),
        make_texture_noise_room(),
        make_curtain_folds_room(),
        make_portrait_window_room(),
        make_occluded_room_line_portrait(),
        make_low_contrast_backlit_portrait_room(),
        make_parallel_soft_ceiling_lines_portrait(),
        make_corner_fan_ceiling_portrait(),
        make_side_window_light_portrait(),
        make_doorway_backlit_portrait(),
        make_venetian_blinds_noise_room(),
        make_diagonal_sunbeam_wall_portrait(),
        make_foreground_shadow_only_portrait(),
        make_hand_nail_jewelry_closeup(),
        make_foreground_phone_card_closeup(),
        make_eyeglasses_face_closeup(),
        make_laptop_keyboard_closeup(),
        make_document_page_closeup(),
        make_receipt_barcode_form_closeup(),
        make_product_package_label_closeup(),
        make_car_dashboard_windshield_closeup(),
        make_clothing_zipper_chain_closeup(),
        make_cabinet_shelf_drawer_closeup(),
        make_wire_mesh_fence_closeup(),
        make_open_book_magazine_closeup(),
        make_striped_textile_closeup(),
        make_brick_wall_texture_closeup(),
        make_outdoor_street_shadow_geometry(),
        make_article_screenshot_embedded_room(),
        make_dark_viewer_screenshot_embedded_room(),
        make_full_frame_dark_room_with_bright_window(),
        make_photo_with_text_overlay_room(),
        make_blinds_cast_shadow_room(),
        make_soft_fabric_closeup(),
        make_technical_diagram_slide(),
        make_mirror_reflection_room(),
        make_beach_natural_texture(),
        make_social_screenshot_room(annotated=False),
        make_social_screenshot_room(annotated=True),
    ]
    manifest = {"cases": cases}
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Created {len(cases)} geometry stress image(s) in {OUT_DIR}")
    return 0


def make_clean_room() -> dict:
    path = OUT_DIR / "clean_room.png"
    img = Image.new("RGB", (900, 650), (226, 224, 216))
    draw = ImageDraw.Draw(img)
    vp = (485, 250)
    draw.rectangle((0, 385, 900, 650), fill=(178, 174, 162))
    draw.rectangle((0, 0, 900, 155), fill=(216, 213, 203))
    draw.line((0, 155, *vp), fill=(80, 78, 72), width=4)
    draw.line((900, 150, *vp), fill=(80, 78, 72), width=4)
    draw.line((0, 385, *vp), fill=(92, 88, 78), width=4)
    draw.line((900, 385, *vp), fill=(92, 88, 78), width=4)
    for x in range(-120, 1050, 110):
        draw.line((x, 650, *vp), fill=(116, 111, 96), width=3)
    for y in (430, 490, 560, 620):
        draw.line((0, y, 900, y), fill=(135, 130, 116), width=2)
    draw.rectangle((340, 205, 540, 360), outline=(64, 83, 118), width=5)
    draw.rectangle((650, 185, 790, 338), outline=(80, 90, 100), width=5)
    img.save(path)
    return {
        "name": "clean_room",
        "image": str(path),
        "min_room_lines": 5,
        "min_long_room_lines": 5,
        "min_long_overlay_room_lines": 4,
        "min_light_shadow_lines": 0,
        "max_light_shadow_lines": 0,
        "forbidden_regions": [],
    }


def make_portrait_clutter() -> dict:
    path = OUT_DIR / "portrait_clutter.png"
    img = Image.new("RGB", (900, 650), (222, 218, 208))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 180), fill=(205, 199, 188))
    draw.rectangle((0, 180, 900, 650), fill=(230, 225, 214))
    # Valid room geometry.
    draw.line((0, 95, 430, 170), fill=(72, 70, 65), width=5)
    draw.line((900, 102, 430, 170), fill=(72, 70, 65), width=5)
    draw.line((70, 395, 430, 170), fill=(82, 78, 70), width=4)
    draw.line((835, 400, 430, 170), fill=(82, 78, 70), width=4)
    draw.rectangle((675, 150, 820, 365), outline=(78, 86, 94), width=5)
    draw.rectangle((90, 175, 220, 360), outline=(78, 86, 94), width=5)
    # Foreground person-like clutter.
    draw.ellipse((265, 185, 635, 600), fill=(185, 133, 103), outline=(105, 68, 50), width=4)
    draw.rectangle((210, 505, 700, 650), fill=(88, 90, 120))
    for offset in range(0, 210, 18):
        draw.arc((210 + offset, 120, 520 + offset, 470), 115, 250, fill=(45, 30, 25), width=6)
    for y in range(520, 645, 18):
        draw.line((220, y, 690, y + 25), fill=(150, 150, 170), width=3)
    img = img.filter(ImageFilter.GaussianBlur(0.25))
    img.save(path)
    return {
        "name": "portrait_clutter",
        "image": str(path),
        "min_room_lines": 2,
        "min_long_room_lines": 2,
        "min_light_shadow_lines": 0,
        "max_light_shadow_lines": 0,
        "forbidden_regions": [[180, 140, 725, 650]],
    }


def make_dark_portrait_room() -> dict:
    path = OUT_DIR / "dark_portrait_room.png"
    img = Image.new("RGB", (900, 650), (78, 70, 62))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 190), fill=(64, 57, 51))
    draw.rectangle((0, 190, 900, 650), fill=(88, 80, 70))
    draw.line((0, 82, 410, 165), fill=(166, 154, 135), width=4)
    draw.line((900, 88, 410, 165), fill=(166, 154, 135), width=4)
    draw.line((25, 430, 410, 165), fill=(146, 134, 116), width=4)
    draw.line((870, 425, 410, 165), fill=(146, 134, 116), width=4)
    draw.rectangle((710, 135, 845, 390), outline=(154, 160, 164), width=5)
    draw.rectangle((55, 155, 180, 370), outline=(132, 136, 140), width=5)
    # Large person-like foreground with hair/textile clutter.
    draw.ellipse((245, 120, 665, 610), fill=(184, 132, 103), outline=(95, 58, 42), width=5)
    draw.rectangle((180, 510, 735, 650), fill=(92, 92, 126))
    for idx in range(24):
        left = 175 + idx * 18
        draw.arc((left, 70, left + 260, 490), 110, 265, fill=(38, 25, 22), width=7)
    img = img.filter(ImageFilter.GaussianBlur(0.3))
    img.save(path)
    return {
        "name": "dark_portrait_room",
        "image": str(path),
        "min_room_lines": 3,
        "min_long_room_lines": 3,
        "min_long_overlay_room_lines": 2,
        "min_light_shadow_lines": 0,
        "max_light_shadow_lines": 0,
        "forbidden_regions": [[165, 90, 750, 650]],
    }


def make_bed_wrinkles() -> dict:
    path = OUT_DIR / "bed_wrinkles.png"
    img = Image.new("RGB", (900, 650), (224, 221, 212))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 280), fill=(217, 212, 201))
    draw.rectangle((0, 280, 900, 650), fill=(238, 236, 230))
    draw.rectangle((20, 125, 880, 300), fill=(154, 124, 92), outline=(90, 70, 52), width=5)
    draw.line((20, 125, 880, 105), fill=(88, 70, 54), width=4)
    draw.line((20, 300, 880, 300), fill=(88, 70, 54), width=4)
    draw.rectangle((690, 70, 830, 255), outline=(85, 91, 98), width=5)
    draw.rectangle((730, 95, 790, 145), fill=(250, 246, 220))
    # Lower fabric clutter that should be ignored as physical geometry.
    for i in range(34):
        y = 330 + (i * 9) % 290
        x1 = 20 + (i * 37) % 760
        x2 = min(890, x1 + 80 + (i * 13) % 180)
        draw.line((x1, y, x2, y + ((i % 7) - 3) * 8), fill=(188, 185, 178), width=3)
    draw.ellipse((250, 230, 610, 560), fill=(178, 150, 128))
    draw.rectangle((185, 505, 685, 650), fill=(220, 218, 210))
    img.save(path)
    return {
        "name": "bed_wrinkles",
        "image": str(path),
        "min_room_lines": 3,
        "min_long_room_lines": 3,
        "min_long_overlay_room_lines": 3,
        "min_light_shadow_lines": 0,
        "max_light_shadow_lines": 0,
        "forbidden_regions": [[0, 300, 900, 650], [205, 220, 680, 650]],
    }


def make_bedside_clutter_portrait_no_room_geometry() -> dict:
    path = OUT_DIR / "bedside_clutter_portrait_no_room_geometry.png"
    img = Image.new("RGB", (900, 650), (82, 74, 66))
    draw = ImageDraw.Draw(img)
    # Soft vignetted room with many short object edges, but no stable wall,
    # ceiling, window, or floor lines that should be used as geometry evidence.
    draw.rectangle((0, 0, 900, 650), fill=(86, 76, 66))
    draw.ellipse((305, -90, 595, 245), fill=(236, 190, 112))
    draw.rectangle((0, 105, 900, 315), fill=(92, 78, 62))
    draw.rectangle((0, 315, 900, 650), fill=(210, 202, 190))

    # Background object clutter: books, lamp, typewriter-like block, papers.
    for idx, x in enumerate(range(25, 190, 28)):
        draw.polygon([(x, 80), (x + 22, 70 + idx * 3), (x + 35, 210), (x + 8, 218)], fill=(74 + idx * 12, 70, 54))
        draw.line((x + 3, 92, x + 25, 88), fill=(130, 120, 92), width=2)
    draw.ellipse((334, 40, 566, 126), fill=(222, 172, 92), outline=(76, 56, 42), width=5)
    draw.rectangle((428, 112, 464, 250), fill=(116, 72, 42))
    draw.ellipse((390, 238, 506, 268), fill=(92, 58, 40))
    draw.rectangle((632, 116, 820, 240), fill=(82, 88, 92), outline=(36, 42, 46), width=4)
    for x in range(650, 805, 21):
        draw.ellipse((x, 202, x + 10, 212), fill=(30, 35, 38))
    draw.polygon([(610, 72), (780, 88), (795, 146), (620, 126)], fill=(226, 222, 202), outline=(120, 114, 100))
    for idx in range(5):
        y = 130 + idx * 22
        draw.polygon([(500, y), (610, y - 12), (670, y + 10), (530, y + 22)], fill=(176, 142, 92), outline=(96, 72, 48))
    draw.polygon([(765, 160), (890, 142), (900, 220), (780, 235)], fill=(210, 204, 188), outline=(130, 124, 112))
    draw.polygon([(780, 226), (900, 212), (900, 300), (780, 290)], fill=(190, 184, 172), outline=(120, 114, 106))

    # Foreground people and bedding cover most potential background geometry.
    draw.ellipse((125, 245, 515, 575), fill=(196, 142, 112), outline=(96, 64, 48), width=4)
    draw.ellipse((430, 230, 760, 570), fill=(188, 132, 104), outline=(96, 64, 48), width=4)
    draw.rectangle((75, 430, 860, 650), fill=(224, 216, 204))
    for idx in range(52):
        x1 = 25 + (idx * 47) % 820
        y1 = 405 + (idx * 19) % 210
        x2 = min(900, x1 + 80 + (idx * 13) % 180)
        draw.line((x1, y1, x2, y1 + ((idx % 7) - 3) * 7), fill=(176, 170, 160), width=3)
    for idx in range(42):
        left = 90 + idx * 15
        draw.arc((left, 170, left + 230, 525), 110, 248, fill=(46, 30, 24), width=5)

    img = img.filter(ImageFilter.GaussianBlur(0.35))
    img.save(path)
    return {
        "name": "bedside_clutter_portrait_no_room_geometry",
        "image": str(path),
        "min_room_lines": 0,
        "max_overlay_room_lines": 0,
        "min_light_shadow_lines": 0,
        "max_light_shadow_lines": 0,
        "forbidden_regions": [[0, 0, 900, 650]],
        "max_overlay_forbidden_fraction": 0.0,
    }


def make_shadow_blocks() -> dict:
    path = OUT_DIR / "shadow_blocks.png"
    img = Image.new("RGB", (900, 650), (219, 220, 212))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 250), fill=(190, 205, 220))
    draw.rectangle((0, 250, 900, 650), fill=(205, 199, 184))
    vp = (455, 245)
    for x in range(-100, 1000, 120):
        draw.line((x, 650, *vp), fill=(116, 111, 100), width=3)
    for y in (330, 410, 520, 615):
        draw.line((0, y, 900, y), fill=(126, 120, 108), width=2)
    # Bright source and long hard shadows.
    draw.rectangle((690, 40, 850, 210), fill=(246, 242, 203), outline=(80, 84, 88), width=4)
    blocks = [(230, 360, 310, 470), (395, 330, 490, 455), (575, 385, 670, 500)]
    for x1, y1, x2, y2 in blocks:
        draw.polygon([(x2, y2), (x2 + 150, y2 + 50), (x2 + 120, y2 + 83), (x1 + 15, y2 + 28)], fill=(44, 42, 39))
        draw.rectangle((x1, y1, x2, y2), fill=(90, 130, 165), outline=(35, 55, 70), width=4)
    img.save(path)
    return {
        "name": "shadow_blocks",
        "image": str(path),
        "min_room_lines": 2,
        "min_long_room_lines": 2,
        "min_long_overlay_room_lines": 2,
        "min_light_shadow_lines": 2,
        "min_long_light_shadow_lines": 2,
        "min_long_overlay_light_shadow_lines": 2,
        "forbidden_regions": [],
    }


def make_window_shadow_room() -> dict:
    path = OUT_DIR / "window_shadow_room.png"
    img = Image.new("RGB", (900, 650), (224, 220, 208))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 250), fill=(218, 215, 205))
    draw.rectangle((0, 250, 900, 650), fill=(190, 184, 170))
    vp = (455, 242)
    draw.line((0, 250, *vp), fill=(102, 96, 84), width=4)
    draw.line((900, 250, *vp), fill=(102, 96, 84), width=4)
    draw.line((0, 650, *vp), fill=(118, 111, 95), width=3)
    draw.line((900, 650, *vp), fill=(118, 111, 95), width=3)
    draw.rectangle((95, 55, 255, 220), outline=(68, 82, 92), width=5)
    draw.line((175, 55, 175, 220), fill=(68, 82, 92), width=3)
    draw.line((95, 138, 255, 138), fill=(68, 82, 92), width=3)
    # Bright window throws long diagonal illumination/shadow borders.
    draw.polygon([(255, 220), (405, 650), (540, 650), (285, 220)], fill=(122, 116, 104))
    draw.polygon([(95, 220), (0, 530), (0, 650), (215, 220)], fill=(246, 240, 214))
    img.save(path)
    return {
        "name": "window_shadow_room",
        "image": str(path),
        "min_room_lines": 3,
        "min_long_room_lines": 3,
        "min_long_overlay_room_lines": 3,
        "min_light_shadow_lines": 2,
        "min_long_light_shadow_lines": 2,
        "min_long_overlay_light_shadow_lines": 2,
        "forbidden_regions": [],
    }


def make_sun_patch_surface() -> dict:
    path = OUT_DIR / "sun_patch_surface.png"
    img = Image.new("RGB", (900, 650), (186, 181, 170))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 650), fill=(178, 172, 160))
    draw.polygon([(120, 105), (510, 70), (760, 650), (335, 650)], fill=(246, 238, 205))
    draw.polygon([(0, 475), (285, 650), (0, 650)], fill=(120, 114, 104))
    img = img.filter(ImageFilter.GaussianBlur(0.25))
    img.save(path)
    return {
        "name": "sun_patch_surface",
        "image": str(path),
        "min_room_lines": 0,
        "min_long_room_lines": 0,
        "min_light_shadow_lines": 2,
        "min_long_light_shadow_lines": 2,
        "min_long_overlay_light_shadow_lines": 2,
        "forbidden_regions": [],
    }


def make_shadow_only_surface() -> dict:
    path = OUT_DIR / "shadow_only_surface.png"
    img = Image.new("RGB", (900, 650), (214, 208, 196))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 650), fill=(214, 208, 196))
    draw.polygon([(175, 0), (325, 0), (795, 650), (615, 650)], fill=(86, 82, 76))
    draw.polygon([(0, 120), (115, 0), (175, 0), (0, 285)], fill=(238, 231, 205))
    img = img.filter(ImageFilter.GaussianBlur(0.35))
    img.save(path)
    return {
        "name": "shadow_only_surface",
        "image": str(path),
        "min_room_lines": 0,
        "min_long_room_lines": 0,
        "min_light_shadow_lines": 2,
        "min_long_light_shadow_lines": 2,
        "min_long_overlay_light_shadow_lines": 2,
        "forbidden_regions": [],
    }


def make_texture_noise_room() -> dict:
    path = OUT_DIR / "texture_noise_room.png"
    img = Image.new("RGB", (900, 650), (225, 221, 210))
    draw = ImageDraw.Draw(img)
    vp = (480, 235)
    draw.rectangle((0, 0, 900, 260), fill=(215, 211, 202))
    draw.rectangle((0, 260, 900, 650), fill=(185, 179, 164))
    draw.line((0, 150, *vp), fill=(82, 78, 70), width=4)
    draw.line((900, 145, *vp), fill=(82, 78, 70), width=4)
    draw.line((0, 465, *vp), fill=(102, 96, 84), width=4)
    draw.line((900, 460, *vp), fill=(102, 96, 84), width=4)
    draw.rectangle((50, 180, 165, 410), outline=(80, 88, 94), width=5)
    draw.rectangle((720, 170, 845, 420), outline=(80, 88, 94), width=5)
    for idx in range(42):
        x = 250 + (idx * 37) % 380
        y = 70 + (idx * 29) % 190
        draw.line((x, y, x + 26 + (idx % 5) * 8, y + ((idx % 7) - 3) * 3), fill=(150, 146, 138), width=2)
    img.save(path)
    return {
        "name": "texture_noise_room",
        "image": str(path),
        "min_room_lines": 3,
        "min_long_room_lines": 3,
        "min_long_overlay_room_lines": 3,
        "min_light_shadow_lines": 0,
        "max_light_shadow_lines": 0,
        "forbidden_min_line_length": 80,
        "forbidden_max_line_length": 180,
        "forbidden_regions": [[230, 55, 675, 280]],
    }


def make_curtain_folds_room() -> dict:
    path = OUT_DIR / "curtain_folds_room.png"
    img = Image.new("RGB", (900, 650), (226, 222, 210))
    draw = ImageDraw.Draw(img)
    vp = (452, 250)
    draw.rectangle((0, 0, 900, 230), fill=(214, 210, 199))
    draw.rectangle((0, 230, 900, 650), fill=(188, 181, 166))
    # Valid room/window geometry.
    draw.line((0, 155, *vp), fill=(85, 80, 72), width=4)
    draw.line((900, 150, *vp), fill=(85, 80, 72), width=4)
    draw.line((0, 520, *vp), fill=(108, 100, 86), width=4)
    draw.line((900, 520, *vp), fill=(108, 100, 86), width=4)
    draw.rectangle((85, 85, 285, 285), outline=(72, 82, 92), width=5)
    draw.line((185, 85, 185, 285), fill=(72, 82, 92), width=3)
    draw.line((85, 185, 285, 185), fill=(72, 82, 92), width=3)
    # Right curtain folds: long, repeated, but not rigid room geometry.
    draw.rectangle((615, 0, 900, 650), fill=(203, 190, 172))
    for x in range(632, 895, 24):
        draw.line((x, 0, x + 18, 650), fill=(160, 145, 126), width=3)
        draw.line((x + 9, 0, x - 8, 650), fill=(232, 220, 200), width=2)
    img = img.filter(ImageFilter.GaussianBlur(0.2))
    img.save(path)
    return {
        "name": "curtain_folds_room",
        "image": str(path),
        "min_room_lines": 3,
        "min_long_room_lines": 3,
        "min_long_overlay_room_lines": 3,
        "min_light_shadow_lines": 0,
        "max_light_shadow_lines": 0,
        "forbidden_regions": [[600, 0, 900, 650]],
    }


def make_portrait_window_room() -> dict:
    path = OUT_DIR / "portrait_window_room.png"
    img = Image.new("RGB", (900, 650), (222, 218, 207))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 190), fill=(205, 200, 188))
    draw.rectangle((0, 190, 900, 650), fill=(228, 223, 213))
    # Room and window/door lines should remain visible around the foreground.
    draw.line((0, 115, 438, 178), fill=(72, 70, 64), width=5)
    draw.line((900, 108, 438, 178), fill=(72, 70, 64), width=5)
    draw.rectangle((650, 80, 835, 350), outline=(70, 84, 94), width=6)
    draw.line((742, 80, 742, 350), fill=(70, 84, 94), width=4)
    draw.line((650, 220, 835, 220), fill=(70, 84, 94), width=4)
    draw.rectangle((58, 145, 210, 375), outline=(82, 88, 96), width=5)
    # Foreground portrait/hair/knit clutter.
    draw.ellipse((260, 130, 640, 590), fill=(190, 137, 108), outline=(105, 68, 50), width=5)
    draw.rectangle((185, 510, 720, 650), fill=(222, 205, 156))
    for idx in range(36):
        left = 185 + idx * 13
        draw.arc((left, 58, left + 230, 520), 104, 260, fill=(45, 29, 22), width=6)
    for idx in range(46):
        x = 190 + (idx * 31) % 515
        y = 515 + (idx * 17) % 120
        draw.line((x, y, x + 58, y + ((idx % 5) - 2) * 8), fill=(176, 156, 104), width=3)
    img = img.filter(ImageFilter.GaussianBlur(0.2))
    img.save(path)
    return {
        "name": "portrait_window_room",
        "image": str(path),
        "min_room_lines": 3,
        "min_long_room_lines": 3,
        "min_long_overlay_room_lines": 2,
        "min_light_shadow_lines": 0,
        "max_light_shadow_lines": 0,
        "forbidden_regions": [[180, 100, 725, 650]],
    }


def make_occluded_room_line_portrait() -> dict:
    path = OUT_DIR / "occluded_room_line_portrait.png"
    img = Image.new("RGB", (900, 650), (224, 220, 210))
    draw = ImageDraw.Draw(img)
    vp = (455, 205)
    draw.rectangle((0, 0, 900, 205), fill=(210, 205, 194))
    draw.rectangle((0, 205, 900, 650), fill=(228, 222, 210))
    # Long room lines are visible only on both sides of the foreground object.
    # The detector should keep those visible pieces, not draw through the body.
    draw.line((0, 92, *vp), fill=(76, 72, 64), width=5)
    draw.line((900, 88, *vp), fill=(76, 72, 64), width=5)
    draw.line((0, 150, *vp), fill=(88, 82, 72), width=4)
    draw.line((900, 145, *vp), fill=(88, 82, 72), width=4)
    draw.line((0, 330, *vp), fill=(94, 86, 74), width=5)
    draw.line((900, 330, *vp), fill=(94, 86, 74), width=5)
    draw.line((0, 405, *vp), fill=(112, 102, 86), width=4)
    draw.line((900, 405, *vp), fill=(112, 102, 86), width=4)

    # Foreground portrait covers the center of the room lines.
    draw.ellipse((310, 115, 590, 565), fill=(194, 138, 108), outline=(100, 63, 46), width=5)
    draw.rectangle((250, 505, 650, 650), fill=(220, 202, 150))
    for idx in range(30):
        left = 282 + idx * 8
        draw.arc((left, 70, left + 170, 520), 104, 262, fill=(46, 30, 24), width=5)
    for idx in range(36):
        x = 260 + (idx * 31) % 390
        y = 510 + (idx * 17) % 125
        draw.line((x, y, x + 55, y + ((idx % 5) - 2) * 8), fill=(174, 152, 98), width=3)

    img = img.filter(ImageFilter.GaussianBlur(0.18))
    img.save(path)
    return {
        "name": "occluded_room_line_portrait",
        "image": str(path),
        "min_room_lines": 4,
        "min_long_room_lines": 4,
        "min_overlay_room_lines": 3,
        "min_long_overlay_room_lines": 3,
        "min_light_shadow_lines": 0,
        "max_light_shadow_lines": 0,
        "forbidden_regions": [[230, 90, 675, 650]],
        "max_overlay_forbidden_fraction": 0.0,
    }


def make_mirror_reflection_room() -> dict:
    path = OUT_DIR / "mirror_reflection_room.png"
    img = Image.new("RGB", (900, 650), (224, 220, 210))
    draw = ImageDraw.Draw(img)
    vp = (430, 230)
    draw.rectangle((0, 0, 900, 210), fill=(212, 207, 196))
    draw.rectangle((0, 210, 900, 650), fill=(190, 182, 166))
    # Real room geometry outside the mirror.
    draw.line((0, 130, *vp), fill=(82, 78, 70), width=5)
    draw.line((900, 125, *vp), fill=(82, 78, 70), width=5)
    draw.line((0, 500, *vp), fill=(104, 96, 82), width=4)
    draw.line((900, 505, *vp), fill=(104, 96, 82), width=4)
    draw.rectangle((70, 105, 235, 315), outline=(74, 84, 92), width=5)
    draw.line((70, 210, 235, 210), fill=(74, 84, 92), width=3)
    draw.line((152, 105, 152, 315), fill=(74, 84, 92), width=3)

    # Mirror/screen: the frame is real, but its internal reflected geometry is
    # not a direct room-line cue and should not be selected as evidence.
    draw.rectangle((520, 90, 850, 440), fill=(118, 128, 134), outline=(46, 50, 54), width=8)
    draw.rectangle((540, 112, 830, 418), fill=(154, 166, 172))
    inner_vp = (780, 210)
    for y in (150, 210, 278, 350):
        draw.line((540, y, *inner_vp), fill=(42, 72, 90), width=4)
    for x in (575, 620, 668, 720, 790):
        draw.line((x, 418, *inner_vp), fill=(42, 72, 90), width=4)
    draw.line((540, 112, 830, 418), fill=(225, 235, 240), width=3)
    draw.line((540, 418, 830, 112), fill=(72, 100, 120), width=3)

    img = img.filter(ImageFilter.GaussianBlur(0.15))
    img.save(path)
    return {
        "name": "mirror_reflection_room",
        "image": str(path),
        "min_room_lines": 3,
        "min_long_room_lines": 3,
        "min_long_overlay_room_lines": 3,
        "min_light_shadow_lines": 0,
        "max_light_shadow_lines": 0,
        "forbidden_regions": [[540, 112, 830, 418]],
    }


def make_low_contrast_backlit_portrait_room() -> dict:
    path = OUT_DIR / "low_contrast_backlit_portrait_room.png"
    img = Image.new("RGB", (900, 900), (86, 74, 64))
    draw = ImageDraw.Draw(img)
    # Dim background room: weak ceiling and side-wall lines should still be
    # found after shadow lifting, but foreground hair/knit clutter must not.
    draw.rectangle((0, 0, 900, 900), fill=(78, 66, 56))
    draw.rectangle((0, 0, 900, 245), fill=(72, 61, 52))
    draw.rectangle((0, 245, 900, 900), fill=(92, 80, 68))
    draw.line((0, 82, 380, 205), fill=(132, 118, 96), width=4)
    draw.line((0, 112, 455, 230), fill=(118, 104, 86), width=3)
    draw.line((0, 540, 455, 230), fill=(105, 94, 78), width=4)
    draw.rectangle((705, 95, 845, 515), outline=(126, 124, 116), width=5)
    draw.line((775, 95, 775, 515), fill=(122, 120, 112), width=3)
    draw.rectangle((52, 232, 220, 548), outline=(112, 112, 108), width=4)
    # Large foreground person-like object.
    draw.ellipse((235, 130, 690, 655), fill=(198, 142, 112), outline=(100, 63, 46), width=5)
    draw.rectangle((120, 590, 790, 900), fill=(224, 203, 150))
    for idx in range(54):
        left = 135 + idx * 10
        draw.arc((left, 55, left + 260, 620), 104, 262, fill=(48, 31, 24), width=6)
    for idx in range(80):
        x = 120 + (idx * 37) % 650
        y = 605 + (idx * 19) % 280
        draw.line((x, y, x + 54, y + ((idx % 7) - 3) * 7), fill=(176, 154, 100), width=3)
    img = img.filter(ImageFilter.GaussianBlur(0.22))
    img.save(path)
    return {
        "name": "low_contrast_backlit_portrait_room",
        "image": str(path),
        "min_room_lines": 2,
        "min_long_room_lines": 2,
        "min_overlay_room_lines": 2,
        "min_long_overlay_room_lines": 2,
        "min_light_shadow_lines": 0,
        "max_light_shadow_lines": 1,
        "forbidden_regions": [[110, 70, 805, 900]],
        "max_overlay_forbidden_fraction": 0.0,
    }


def make_parallel_soft_ceiling_lines_portrait() -> dict:
    path = OUT_DIR / "parallel_soft_ceiling_lines_portrait.png"
    img = Image.new("RGB", (900, 900), (88, 78, 68))
    draw = ImageDraw.Draw(img)
    # Dark room with multiple weak, parallel ceiling/wall bands in the background.
    draw.rectangle((0, 0, 900, 900), fill=(88, 78, 68))
    draw.rectangle((0, 0, 900, 250), fill=(70, 62, 54))
    draw.rectangle((0, 250, 900, 900), fill=(98, 86, 74))
    for offset, color, width in [
        (0, (136, 124, 104), 3),
        (32, (122, 110, 92), 3),
        (64, (116, 104, 88), 3),
        (96, (108, 98, 84), 3),
    ]:
        draw.line((0, 62 + offset, 395, 168 + offset), fill=color, width=width)
    draw.line((0, 535, 420, 248), fill=(106, 94, 80), width=4)
    draw.rectangle((710, 96, 845, 520), outline=(126, 124, 116), width=5)
    # Large foreground portrait and hair/textile clutter should clip the room
    # bands, not replace them as evidence.
    draw.ellipse((260, 140, 690, 650), fill=(198, 142, 112), outline=(100, 63, 46), width=5)
    draw.rectangle((220, 610, 710, 900), fill=(224, 204, 150))
    for idx in range(40):
        left = 225 + idx * 10
        draw.arc((left, 70, left + 250, 630), 104, 262, fill=(48, 31, 24), width=6)
    for idx in range(84):
        x = 220 + (idx * 37) % 480
        y = 615 + (idx * 17) % 270
        draw.line((x, y, x + 56, y + ((idx % 7) - 3) * 7), fill=(176, 154, 100), width=3)
    img = img.filter(ImageFilter.GaussianBlur(0.24))
    img.save(path)
    return {
        "name": "parallel_soft_ceiling_lines_portrait",
        "image": str(path),
        "min_room_lines": 4,
        "min_long_room_lines": 4,
        "max_overlay_room_lines": 0,
        "min_light_shadow_lines": 0,
        "max_light_shadow_lines": 1,
        "expected_physical_geometry_evidence_quality": "none",
        "forbidden_regions": [[210, 60, 730, 900]],
    }


def make_corner_fan_ceiling_portrait() -> dict:
    path = OUT_DIR / "corner_fan_ceiling_portrait.png"
    img = Image.new("RGB", (900, 900), (136, 118, 96))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 235), fill=(96, 82, 66))
    draw.rectangle((0, 235, 900, 900), fill=(138, 120, 98))
    draw.rectangle((705, 110, 875, 610), outline=(82, 76, 68), width=6)
    draw.line((808, 110, 808, 610), fill=(92, 84, 74), width=4)
    draw.line((875, 110, 875, 610), fill=(54, 50, 45), width=6)
    # A dense local corner fan should collapse to one representative ceiling
    # boundary in the public overlay.
    for offset, color in [
        (0, (158, 142, 112)),
        (18, (146, 130, 104)),
        (36, (138, 122, 98)),
        (54, (132, 116, 94)),
        (72, (126, 112, 92)),
    ]:
        draw.line((-20, 150 + offset, 230, 82 + offset // 2), fill=color, width=4)
    draw.line((-20, 286, 262, 128), fill=(218, 192, 142), width=5)
    draw.line((0, 92, 280, 158), fill=(84, 72, 60), width=3)
    # Large portrait and textile clutter must not become evidence.
    draw.ellipse((245, 105, 640, 650), fill=(204, 146, 112), outline=(118, 72, 50), width=5)
    draw.rectangle((130, 610, 700, 900), fill=(224, 194, 132))
    for idx in range(34):
        left = 212 + idx * 11
        draw.arc((left, 58, left + 220, 650), 104, 265, fill=(72, 44, 30), width=6)
    for idx in range(90):
        x = 135 + (idx * 41) % 560
        y = 622 + (idx * 19) % 250
        draw.line((x, y, x + 58, y + ((idx % 7) - 3) * 7), fill=(170, 142, 86), width=3)
    img = img.filter(ImageFilter.GaussianBlur(0.22))
    img.save(path)
    return {
        "name": "corner_fan_ceiling_portrait",
        "image": str(path),
        "min_room_lines": 4,
        "min_long_room_lines": 3,
        "min_overlay_room_lines": 2,
        "max_overlay_room_lines": 3,
        "min_long_overlay_room_lines": 2,
        "min_light_shadow_lines": 0,
        "max_light_shadow_lines": 0,
        "expected_room_evidence_quality": "weak",
        "expected_physical_geometry_evidence_quality": "weak",
        "forbidden_regions": [[230, 80, 730, 900], [105, 610, 835, 900]],
        "max_overlay_forbidden_fraction": 0.0,
        "required_overlay_line_regions": [
            {"box": [0, 160, 255, 285], "min_count": 1, "max_count": 1, "min_line_length": 120},
            {"box": [780, 250, 895, 630], "min_count": 1, "max_count": 2, "min_line_length": 160}
        ],
    }


def make_side_window_light_portrait() -> dict:
    path = OUT_DIR / "side_window_light_portrait.png"
    img = Image.new("RGB", (900, 900), (118, 104, 88))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 900), fill=(96, 84, 72))
    draw.rectangle((710, 0, 900, 900), fill=(225, 214, 184))
    draw.rectangle((0, 0, 900, 210), fill=(82, 72, 62))
    draw.line((0, 88, 360, 190), fill=(118, 106, 88), width=3)
    draw.line((0, 570, 420, 245), fill=(100, 90, 76), width=3)
    # Hard light/shadow boundary on the background wall.
    draw.polygon([(682, 0), (810, 0), (900, 900), (760, 900)], fill=(238, 226, 190))
    draw.line((704, 0, 772, 900), fill=(250, 238, 205), width=6)
    draw.line((748, 0, 842, 900), fill=(78, 69, 60), width=5)
    # Foreground should be ignored.
    draw.ellipse((230, 130, 690, 650), fill=(198, 142, 112), outline=(100, 63, 46), width=5)
    draw.rectangle((130, 590, 790, 900), fill=(226, 205, 152))
    for idx in range(58):
        left = 130 + idx * 10
        draw.arc((left, 58, left + 260, 630), 104, 262, fill=(48, 31, 24), width=6)
    img = img.filter(ImageFilter.GaussianBlur(0.18))
    img.save(path)
    return {
        "name": "side_window_light_portrait",
        "image": str(path),
        "min_room_lines": 0,
        "max_overlay_room_lines": 1,
        "min_light_shadow_lines": 2,
        "min_long_light_shadow_lines": 2,
        "min_long_overlay_light_shadow_lines": 2,
        "forbidden_regions": [[120, 70, 805, 900]],
    }


def make_doorway_backlit_portrait() -> dict:
    path = OUT_DIR / "doorway_backlit_portrait.png"
    img = Image.new("RGB", (900, 900), (96, 86, 76))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 900), fill=(86, 76, 66))
    draw.rectangle((0, 0, 900, 180), fill=(76, 68, 58))
    draw.rectangle((0, 180, 900, 900), fill=(106, 94, 80))
    # Doorway and ceiling/baseboard lines remain valid scene geometry around
    # the foreground portrait.
    draw.rectangle((640, 95, 840, 720), fill=(58, 52, 47), outline=(172, 162, 135), width=7)
    draw.line((640, 95, 840, 95), fill=(215, 202, 160), width=5)
    draw.line((640, 95, 640, 720), fill=(208, 196, 160), width=5)
    draw.line((840, 95, 840, 720), fill=(196, 184, 152), width=5)
    draw.line((0, 130, 450, 208), fill=(134, 120, 96), width=4)
    draw.line((0, 620, 450, 250), fill=(118, 106, 86), width=4)
    # Back light strip on the wall/floor.
    draw.polygon([(720, 96), (806, 96), (900, 900), (792, 900)], fill=(222, 205, 156))
    draw.line((718, 96, 790, 900), fill=(238, 222, 172), width=5)
    draw.line((806, 96, 890, 900), fill=(54, 48, 43), width=5)
    # Large foreground person-like clutter.
    draw.ellipse((230, 135, 680, 660), fill=(198, 142, 112), outline=(100, 63, 46), width=5)
    draw.rectangle((120, 595, 800, 900), fill=(222, 200, 148))
    for idx in range(58):
        left = 130 + idx * 10
        draw.arc((left, 60, left + 265, 635), 104, 262, fill=(46, 30, 23), width=6)
    for idx in range(80):
        x = 130 + (idx * 39) % 660
        y = 610 + (idx * 23) % 270
        draw.line((x, y, x + 62, y + ((idx % 7) - 3) * 8), fill=(172, 150, 96), width=3)
    img = img.filter(ImageFilter.GaussianBlur(0.18))
    img.save(path)
    return {
        "name": "doorway_backlit_portrait",
        "image": str(path),
        "min_room_lines": 3,
        "min_long_room_lines": 1,
        "min_light_shadow_lines": 1,
        "min_long_light_shadow_lines": 1,
        "forbidden_regions": [[115, 85, 805, 900]],
        "max_overlay_forbidden_fraction": 0.0,
    }


def make_venetian_blinds_noise_room() -> dict:
    path = OUT_DIR / "venetian_blinds_noise_room.png"
    img = Image.new("RGB", (900, 650), (224, 220, 210))
    draw = ImageDraw.Draw(img)
    vp = (455, 245)
    draw.rectangle((0, 0, 900, 230), fill=(214, 210, 198))
    draw.rectangle((0, 230, 900, 650), fill=(190, 182, 166))
    draw.line((0, 142, *vp), fill=(84, 78, 70), width=5)
    draw.line((900, 136, *vp), fill=(84, 78, 70), width=5)
    draw.line((0, 500, *vp), fill=(104, 96, 82), width=4)
    draw.line((900, 505, *vp), fill=(104, 96, 82), width=4)
    # Window frame is valid, repeated blind slats inside should not dominate
    # the user-facing room-line overlay.
    draw.rectangle((90, 78, 355, 355), fill=(236, 230, 208), outline=(66, 78, 88), width=7)
    draw.line((222, 78, 222, 355), fill=(66, 78, 88), width=5)
    draw.line((90, 216, 355, 216), fill=(66, 78, 88), width=5)
    for y in range(108, 340, 18):
        draw.line((105, y, 340, y + 5), fill=(155, 148, 128), width=3)
        draw.line((105, y + 8, 340, y + 12), fill=(246, 238, 210), width=2)
    draw.rectangle((665, 110, 835, 400), outline=(72, 82, 92), width=5)
    img = img.filter(ImageFilter.GaussianBlur(0.12))
    img.save(path)
    return {
        "name": "venetian_blinds_noise_room",
        "image": str(path),
        "min_room_lines": 4,
        "min_long_room_lines": 4,
        "min_long_overlay_room_lines": 3,
        "max_overlay_room_lines": 6,
        "min_light_shadow_lines": 0,
        "max_light_shadow_lines": 0,
        "forbidden_regions": [[103, 104, 342, 344]],
        "forbidden_min_line_length": 90,
        "max_overlay_forbidden_fraction": 0.25,
    }


def make_diagonal_sunbeam_wall_portrait() -> dict:
    path = OUT_DIR / "diagonal_sunbeam_wall_portrait.png"
    img = Image.new("RGB", (900, 900), (132, 118, 98))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 900), fill=(110, 96, 82))
    draw.rectangle((0, 0, 900, 185), fill=(92, 82, 70))
    draw.line((0, 96, 420, 205), fill=(130, 116, 94), width=4)
    draw.line((0, 600, 420, 238), fill=(106, 94, 78), width=4)
    draw.rectangle((725, 92, 855, 500), outline=(124, 122, 112), width=5)
    # A bright triangular sunbeam on the wall should be treated as light/shadow,
    # while foreground hair and knit texture remain ignored.
    draw.polygon([(0, 250), (315, 130), (900, 790), (900, 900), (660, 900)], fill=(235, 218, 166))
    draw.line((0, 250, 315, 130), fill=(246, 232, 182), width=5)
    draw.line((315, 130, 900, 790), fill=(68, 58, 50), width=5)
    draw.ellipse((235, 140, 690, 660), fill=(198, 142, 112), outline=(100, 63, 46), width=5)
    draw.rectangle((120, 590, 795, 900), fill=(222, 200, 148))
    for idx in range(60):
        left = 130 + idx * 10
        draw.arc((left, 60, left + 265, 635), 104, 262, fill=(47, 30, 23), width=6)
    for idx in range(82):
        x = 120 + (idx * 41) % 660
        y = 600 + (idx * 19) % 280
        draw.line((x, y, x + 56, y + ((idx % 7) - 3) * 7), fill=(174, 152, 98), width=3)
    img = img.filter(ImageFilter.GaussianBlur(0.18))
    img.save(path)
    return {
        "name": "diagonal_sunbeam_wall_portrait",
        "image": str(path),
        "min_room_lines": 0,
        "max_overlay_room_lines": 1,
        "min_light_shadow_lines": 1,
        "min_long_light_shadow_lines": 1,
        "min_long_overlay_light_shadow_lines": 1,
        "long_light_shadow_line_min_fraction": 0.075,
        "long_overlay_light_shadow_line_min_fraction": 0.075,
        "forbidden_regions": [[115, 85, 805, 900]],
    }


def make_foreground_shadow_only_portrait() -> dict:
    path = OUT_DIR / "foreground_shadow_only_portrait.png"
    img = Image.new("RGB", (900, 900), (122, 112, 100))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 900), fill=(122, 112, 100))
    draw.rectangle((0, 0, 900, 210), fill=(112, 102, 92))
    # Large foreground subject with a hard illumination boundary on the subject
    # only. This should not be promoted as scene light/shadow geometry.
    draw.ellipse((230, 95, 690, 635), fill=(196, 138, 108), outline=(106, 66, 48), width=5)
    draw.rectangle((145, 590, 770, 900), fill=(196, 150, 106))
    draw.polygon([(185, 95), (395, 95), (760, 900), (515, 900)], fill=(236, 196, 144))
    draw.line((392, 95, 755, 900), fill=(248, 220, 170), width=8)
    draw.line((410, 95, 775, 900), fill=(76, 58, 48), width=8)
    for idx in range(30):
        left = 205 + idx * 14
        draw.arc((left, 40, left + 250, 650), 105, 265, fill=(62, 38, 30), width=6)
    for idx in range(55):
        x = 145 + (idx * 47) % 610
        y = 615 + (idx * 23) % 255
        draw.line((x, y, x + 72, y + ((idx % 5) - 2) * 6), fill=(158, 112, 74), width=3)
    img = img.filter(ImageFilter.GaussianBlur(0.18))
    img.save(path)
    return {
        "name": "foreground_shadow_only_portrait",
        "image": str(path),
        "max_overlay_room_lines": 0,
        "max_light_shadow_lines": 0,
        "expected_physical_geometry_evidence_quality": "none",
        "forbidden_regions": [[120, 70, 800, 900]],
        "max_overlay_forbidden_fraction": 0.0,
    }


def make_hand_nail_jewelry_closeup() -> dict:
    path = OUT_DIR / "hand_nail_jewelry_closeup.png"
    img = Image.new("RGB", (900, 900), (204, 156, 126))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 900), fill=(198, 150, 122))
    # Soft close-up skin/knit background.
    for idx in range(70):
        x = -40 + (idx * 61) % 980
        y = 35 + (idx * 37) % 830
        draw.line((x, y, x + 130, y + ((idx % 5) - 2) * 9), fill=(178, 126, 96), width=3)
    # Fingers with nail tips: many short high-contrast straight edges that must
    # not be promoted as room or light/shadow geometry.
    finger_specs = [
        (120, 230, -14),
        (250, 160, -5),
        (385, 150, 4),
        (520, 170, 11),
        (650, 245, 18),
    ]
    for idx, (x, y, angle) in enumerate(finger_specs):
        # Draw a long rounded finger as rotated-looking polygon strips.
        draw.rounded_rectangle((x, y, x + 82, y + 420), radius=40, fill=(224, 166, 132), outline=(154, 96, 78), width=4)
        nail_y = y + 18
        draw.rounded_rectangle((x + 13, nail_y, x + 69, nail_y + 72), radius=22, fill=(238, 188, 178), outline=(144, 92, 86), width=3)
        draw.rectangle((x + 13, nail_y, x + 69, nail_y + 18), fill=(252, 246, 232))
        draw.line((x + 14, nail_y + 19, x + 68, nail_y + 19), fill=(255, 255, 244), width=4)
        draw.line((x + 16, nail_y + 68, x + 66, nail_y + 68), fill=(156, 96, 86), width=2)
        if idx in {1, 3}:
            ring_y = y + 265
            draw.rectangle((x + 2, ring_y, x + 80, ring_y + 16), fill=(215, 178, 74))
            draw.line((x + 2, ring_y + 17, x + 80, ring_y + 17), fill=(112, 82, 34), width=3)
    # Palm/foreground mass covers the lower half; there is no stable background
    # wall/floor/door/window geometry here.
    draw.ellipse((110, 505, 790, 1030), fill=(218, 160, 126), outline=(154, 96, 76), width=5)
    for idx in range(42):
        x = 80 + (idx * 49) % 735
        y = 600 + (idx * 29) % 260
        draw.arc((x - 30, y - 25, x + 110, y + 45), 185, 350, fill=(164, 104, 82), width=3)
    img = img.filter(ImageFilter.GaussianBlur(0.22))
    img.save(path)
    return {
        "name": "hand_nail_jewelry_closeup",
        "image": str(path),
        "max_overlay_room_lines": 0,
        "max_light_shadow_lines": 0,
        "expected_physical_geometry_evidence_quality": "none",
        "forbidden_regions": [[0, 0, 900, 900]],
        "max_room_forbidden_fraction": 1.0,
        "max_overlay_forbidden_fraction": 0.0,
    }


def make_foreground_phone_card_closeup() -> dict:
    path = OUT_DIR / "foreground_phone_card_closeup.png"
    img = Image.new("RGB", (900, 900), (192, 148, 122))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 900), fill=(190, 146, 120))
    # Soft close-up fabric/skin background with no stable wall, floor, ceiling,
    # door, or window geometry.
    for idx in range(76):
        x = -55 + (idx * 73) % 1000
        y = 25 + (idx * 41) % 850
        draw.line((x, y, x + 120, y + ((idx % 7) - 3) * 8), fill=(168, 122, 98), width=3)
    # Hands wrapping a foreground phone/card. The long hard edges are object
    # boundaries and screen/card details, not physical scene geometry.
    draw.ellipse((62, 360, 335, 930), fill=(222, 162, 128), outline=(150, 92, 74), width=5)
    draw.ellipse((565, 330, 855, 930), fill=(222, 162, 128), outline=(150, 92, 74), width=5)
    phone = [(254, 175), (704, 118), (764, 724), (318, 790)]
    screen = [(288, 218), (670, 171), (718, 682), (344, 736)]
    draw.polygon(phone, fill=(34, 38, 42), outline=(10, 12, 14))
    for a, b in zip(phone, phone[1:] + phone[:1]):
        draw.line((*a, *b), fill=(12, 14, 18), width=12)
        draw.line((*a, *b), fill=(116, 124, 130), width=3)
    draw.polygon(screen, fill=(224, 230, 220))
    for a, b in zip(screen, screen[1:] + screen[:1]):
        draw.line((*a, *b), fill=(58, 66, 72), width=4)
    # Interface/text-like straight strokes on the foreground object.
    for idx, y in enumerate(range(260, 655, 55)):
        left = 325 + (idx % 3) * 18
        right = 675 - (idx % 4) * 35
        skew = -12 + (idx % 5) * 5
        draw.line((left, y, right, y + skew), fill=(88, 104, 118), width=6)
        draw.line((left + 14, y + 20, right - 55, y + 18 + skew), fill=(168, 180, 176), width=4)
    draw.rectangle((386, 690, 580, 716), fill=(186, 196, 190), outline=(72, 82, 84), width=3)
    for idx in range(5):
        x = 110 + idx * 31
        draw.rounded_rectangle((x, 255 + idx * 20, x + 78, 620 + idx * 9), radius=38, fill=(226, 166, 132), outline=(158, 98, 78), width=3)
        draw.line((x + 18, 291 + idx * 20, x + 68, 292 + idx * 20), fill=(248, 226, 206), width=3)
    for idx in range(5):
        x = 710 - idx * 28
        draw.rounded_rectangle((x, 250 + idx * 22, x + 82, 625 + idx * 12), radius=40, fill=(226, 166, 132), outline=(158, 98, 78), width=3)
        draw.line((x + 13, 286 + idx * 22, x + 69, 284 + idx * 22), fill=(248, 226, 206), width=3)
    img = img.filter(ImageFilter.GaussianBlur(0.2))
    img.save(path)
    return {
        "name": "foreground_phone_card_closeup",
        "image": str(path),
        "max_overlay_room_lines": 0,
        "max_light_shadow_lines": 0,
        "expected_physical_geometry_evidence_quality": "none",
        "forbidden_regions": [[0, 0, 900, 900]],
        "max_room_forbidden_fraction": 1.0,
        "max_overlay_forbidden_fraction": 0.0,
    }


def make_eyeglasses_face_closeup() -> dict:
    path = OUT_DIR / "eyeglasses_face_closeup.png"
    img = Image.new("RGB", (900, 900), (206, 154, 126))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 900), fill=(198, 146, 118))
    # Close-up face/hair fills the frame; straight edges belong to glasses,
    # brows, makeup, and highlights, not to room or light/shadow geometry.
    for idx in range(64):
        left = -80 + idx * 18
        draw.arc((left, -35, left + 390, 960), 98, 262, fill=(55, 34, 28), width=7)
    draw.ellipse((132, 82, 768, 865), fill=(222, 164, 132), outline=(146, 88, 70), width=5)
    draw.ellipse((202, 260, 398, 452), fill=(248, 226, 206), outline=(118, 76, 66), width=4)
    draw.ellipse((502, 260, 698, 452), fill=(248, 226, 206), outline=(118, 76, 66), width=4)
    draw.ellipse((274, 318, 328, 374), fill=(52, 36, 32))
    draw.ellipse((574, 318, 628, 374), fill=(52, 36, 32))
    # Angular glasses frames and temples are the hard foreground contours that
    # should be rejected as evidence.
    left_frame = [(172, 238), (420, 250), (400, 465), (188, 452)]
    right_frame = [(480, 250), (728, 238), (712, 452), (500, 465)]
    for frame in (left_frame, right_frame):
        for a, b in zip(frame, frame[1:] + frame[:1]):
            draw.line((*a, *b), fill=(20, 24, 28), width=11)
            draw.line((*a, *b), fill=(122, 130, 136), width=3)
    draw.line((420, 330, 480, 330), fill=(18, 22, 26), width=9)
    draw.line((150, 305, 22, 235), fill=(18, 22, 26), width=8)
    draw.line((750, 305, 878, 235), fill=(18, 22, 26), width=8)
    draw.line((205, 258, 392, 268), fill=(255, 248, 224), width=4)
    draw.line((512, 268, 700, 258), fill=(255, 248, 224), width=4)
    draw.line((220, 230, 388, 205), fill=(74, 42, 36), width=8)
    draw.line((512, 205, 680, 230), fill=(74, 42, 36), width=8)
    draw.line((365, 505, 535, 500), fill=(156, 80, 76), width=7)
    draw.line((385, 540, 515, 537), fill=(114, 58, 56), width=4)
    for idx in range(20):
        x = 165 + (idx * 41) % 570
        y = 620 + (idx * 23) % 190
        draw.line((x, y, x + 88, y + ((idx % 5) - 2) * 6), fill=(184, 118, 94), width=3)
    img = img.filter(ImageFilter.GaussianBlur(0.2))
    img.save(path)
    return {
        "name": "eyeglasses_face_closeup",
        "image": str(path),
        "max_overlay_room_lines": 0,
        "max_light_shadow_lines": 0,
        "expected_physical_geometry_evidence_quality": "none",
        "forbidden_regions": [[0, 0, 900, 900]],
        "max_room_forbidden_fraction": 1.0,
        "max_overlay_forbidden_fraction": 0.0,
    }


def make_laptop_keyboard_closeup() -> dict:
    path = OUT_DIR / "laptop_keyboard_closeup.png"
    img = Image.new("RGB", (900, 650), (116, 112, 108))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 650), fill=(112, 108, 104))
    # A foreground laptop fills the frame. Screen bezel, keyboard rows, key
    # borders, and trackpad edges are object/UI contours, not room geometry.
    draw.polygon([(120, 30), (790, 50), (760, 305), (150, 286)], fill=(34, 38, 42), outline=(12, 14, 16))
    draw.polygon([(160, 66), (750, 80), (728, 266), (182, 252)], fill=(188, 196, 188))
    for idx, y in enumerate(range(100, 235, 28)):
        draw.line((210, y, 700, y + 8 - idx), fill=(126, 140, 146), width=5)
        draw.line((230, y + 13, 675, y + 19 - idx), fill=(220, 226, 216), width=3)
    draw.polygon([(30, 310), (870, 315), (900, 650), (0, 650)], fill=(58, 62, 64), outline=(22, 24, 26))
    for row, y in enumerate(range(340, 542, 42)):
        x0 = 64 + row * 18
        key_w = 52
        gap = 12
        for col in range(12):
            x = x0 + col * (key_w + gap)
            if x > 835:
                continue
            draw.rounded_rectangle((x, y, x + key_w, y + 26), radius=4, fill=(94, 100, 102), outline=(26, 28, 30), width=3)
            draw.line((x + 9, y + 12, x + key_w - 10, y + 12), fill=(154, 160, 158), width=2)
        draw.line((50, y + 34, 850, y + 42), fill=(32, 34, 36), width=3)
    draw.rounded_rectangle((345, 570, 555, 628), radius=8, fill=(88, 94, 96), outline=(28, 30, 32), width=4)
    draw.line((342, 570, 558, 577), fill=(158, 164, 162), width=2)
    # Hands/wrists at the bottom make the laptop clearly a foreground object.
    draw.ellipse((-70, 510, 280, 760), fill=(210, 154, 122), outline=(130, 82, 66), width=5)
    draw.ellipse((620, 500, 970, 760), fill=(210, 154, 122), outline=(130, 82, 66), width=5)
    for idx in range(16):
        x = 20 + (idx * 53) % 820
        y = 314 + (idx * 17) % 270
        draw.line((x, y, x + 95, y + ((idx % 5) - 2) * 6), fill=(122, 128, 126), width=2)
    img = img.filter(ImageFilter.GaussianBlur(0.18))
    img.save(path)
    return {
        "name": "laptop_keyboard_closeup",
        "image": str(path),
        "max_overlay_room_lines": 0,
        "max_light_shadow_lines": 0,
        "expected_physical_geometry_evidence_quality": "none",
        "forbidden_regions": [[0, 0, 900, 650]],
        "max_room_forbidden_fraction": 1.0,
        "max_overlay_forbidden_fraction": 0.0,
    }


def make_document_page_closeup() -> dict:
    path = OUT_DIR / "document_page_closeup.png"
    img = Image.new("RGB", (900, 650), (180, 154, 126))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 650), fill=(178, 150, 120))
    # A photographed sheet fills the frame. Page edges, table rules, and text
    # rows are foreground document geometry, not room or light/shadow evidence.
    page = [(150, 38), (780, 18), (845, 602), (92, 625)]
    inner = [(182, 78), (744, 62), (792, 560), (132, 580)]
    draw.polygon(page, fill=(232, 226, 206), outline=(84, 76, 66))
    for a, b in zip(page, page[1:] + page[:1]):
        draw.line((*a, *b), fill=(82, 74, 64), width=7)
    draw.polygon(inner, fill=(244, 240, 222))
    for a, b in zip(inner, inner[1:] + inner[:1]):
        draw.line((*a, *b), fill=(176, 166, 146), width=3)
    for idx, y in enumerate(range(112, 505, 38)):
        x1 = 210 + (idx % 3) * 18
        x2 = 725 - (idx % 4) * 44
        skew = -7 + (idx % 5) * 3
        draw.line((x1, y, x2, y + skew), fill=(82, 90, 94), width=5)
        draw.line((x1 + 22, y + 15, x2 - 75, y + 14 + skew), fill=(154, 160, 154), width=3)
    # Table-like section with long horizontal and vertical rules.
    for y in (318, 360, 402, 444):
        draw.line((205, y, 735, y - 4), fill=(98, 104, 100), width=4)
    for x in (315, 475, 635):
        draw.line((x, 304, x + 24, 462), fill=(112, 116, 108), width=4)
    draw.rounded_rectangle((54, 470, 245, 690), radius=70, fill=(214, 156, 122), outline=(134, 84, 66), width=5)
    draw.rounded_rectangle((655, 465, 945, 705), radius=76, fill=(214, 156, 122), outline=(134, 84, 66), width=5)
    for idx in range(20):
        x = 40 + (idx * 67) % 800
        y = 42 + (idx * 29) % 560
        draw.line((x, y, x + 72, y + ((idx % 5) - 2) * 7), fill=(154, 116, 90), width=2)
    img = img.filter(ImageFilter.GaussianBlur(0.18))
    img.save(path)
    return {
        "name": "document_page_closeup",
        "image": str(path),
        "max_overlay_room_lines": 0,
        "max_light_shadow_lines": 0,
        "expected_physical_geometry_evidence_quality": "none",
        "forbidden_regions": [[0, 0, 900, 650]],
        "max_room_forbidden_fraction": 1.0,
        "max_overlay_forbidden_fraction": 0.0,
    }


def make_receipt_barcode_form_closeup() -> dict:
    path = OUT_DIR / "receipt_barcode_form_closeup.png"
    img = Image.new("RGB", (900, 650), (164, 138, 112))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 650), fill=(162, 136, 110))
    for idx in range(58):
        x = -80 + (idx * 67) % 1040
        y = 18 + (idx * 43) % 610
        draw.line((x, y, x + 118, y + ((idx % 7) - 3) * 5), fill=(136, 108, 84), width=3)

    # A receipt/form fills the frame. Its long page edges, barcode bars, QR
    # modules, table rules, and text rows are foreground print geometry.
    receipt = [(246, 28), (676, 54), (628, 624), (196, 594)]
    inner = [(284, 70), (638, 90), (596, 574), (236, 550)]
    draw.polygon(receipt, fill=(235, 232, 212), outline=(76, 68, 58))
    for a, b in zip(receipt, receipt[1:] + receipt[:1]):
        draw.line((*a, *b), fill=(76, 68, 58), width=7)
    draw.polygon(inner, fill=(248, 246, 226))
    for a, b in zip(inner, inner[1:] + inner[:1]):
        draw.line((*a, *b), fill=(178, 170, 150), width=3)

    for idx, y in enumerate(range(112, 314, 28)):
        x1 = 316 + (idx % 3) * 10
        x2 = 608 - (idx % 4) * 32
        skew = 2 + (idx % 5)
        draw.line((x1, y, x2, y + skew), fill=(78, 84, 84), width=4)
        draw.line((x1 + 20, y + 12, x2 - 72, y + 13 + skew), fill=(154, 158, 150), width=3)

    # Form/table section with long horizontal and vertical rules.
    table_top = 340
    for y in (table_top, table_top + 36, table_top + 72, table_top + 108):
        draw.line((278, y, 590, y + 19), fill=(88, 94, 90), width=4)
    for x in (360, 454, 540):
        draw.line((x, 330, x - 18, 462), fill=(96, 100, 92), width=4)

    # Barcode: many high-contrast foreground vertical strokes.
    barcode_x0 = 294
    for idx in range(34):
        x = barcode_x0 + idx * 7
        width = 2 + (idx * 5) % 5
        y1 = 480 + (idx % 3)
        y2 = 552 - (idx % 4) * 2
        draw.rectangle((x, y1, x + width, y2), fill=(44, 48, 48))
    draw.line((284, 470, 548, 488), fill=(120, 126, 118), width=3)
    draw.line((284, 562, 548, 582), fill=(120, 126, 118), width=3)

    # QR-like block: dense local square grid, not scene geometry.
    qr_origin = (518, 176)
    module = 10
    qr_pattern = [
        "1111111001011",
        "1000001010010",
        "1011101011111",
        "1011101000100",
        "1011101110111",
        "1000001001001",
        "1111111010101",
        "0000000011010",
        "1101011110011",
        "0110100011100",
        "1011111010111",
        "0100010010001",
        "1110111111101",
    ]
    ox, oy = qr_origin
    draw.rectangle((ox - 9, oy - 8, ox + module * 13 + 10, oy + module * 13 + 10), fill=(238, 238, 222))
    for row, bits in enumerate(qr_pattern):
        for col, bit in enumerate(bits):
            if bit == "1":
                x = ox + col * module
                y = oy + row * module
                draw.rectangle((x, y, x + module - 2, y + module - 2), fill=(48, 52, 52))

    draw.rounded_rectangle((102, 430, 314, 690), radius=78, fill=(218, 160, 126), outline=(134, 84, 66), width=5)
    draw.rounded_rectangle((596, 448, 904, 704), radius=78, fill=(218, 160, 126), outline=(134, 84, 66), width=5)
    for idx in range(20):
        x = 85 + (idx * 43) % 745
        y = 430 + (idx * 21) % 180
        draw.line((x, y, x + 78, y + ((idx % 5) - 2) * 5), fill=(166, 116, 88), width=2)

    img = img.filter(ImageFilter.GaussianBlur(0.18))
    img.save(path)
    return {
        "name": "receipt_barcode_form_closeup",
        "image": str(path),
        "max_overlay_room_lines": 0,
        "max_light_shadow_lines": 0,
        "expected_physical_geometry_evidence_quality": "none",
        "forbidden_regions": [[0, 0, 900, 650]],
        "max_room_forbidden_fraction": 1.0,
        "max_overlay_forbidden_fraction": 0.0,
    }


def make_product_package_label_closeup() -> dict:
    path = OUT_DIR / "product_package_label_closeup.png"
    img = Image.new("RGB", (900, 650), (154, 126, 100))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 650), fill=(154, 126, 100))
    for idx in range(54):
        x = -70 + (idx * 73) % 1040
        y = 22 + (idx * 41) % 610
        draw.line((x, y, x + 124, y + ((idx % 7) - 3) * 6), fill=(126, 98, 74), width=3)

    # A foreground product package fills the frame. Its box seams, label frame,
    # nutrition table, decorative stripes, and barcode are object/print
    # contours, not room or light/shadow evidence.
    front = [(132, 70), (704, 38), (812, 586), (198, 622)]
    side = [(704, 38), (812, 88), (864, 612), (812, 586)]
    label = [(210, 118), (662, 96), (742, 540), (250, 566)]
    draw.polygon(front, fill=(216, 198, 158), outline=(74, 62, 48))
    draw.polygon(side, fill=(184, 158, 122), outline=(74, 62, 48))
    for poly in (front, side):
        for a, b in zip(poly, poly[1:] + poly[:1]):
            draw.line((*a, *b), fill=(72, 60, 46), width=8)
            draw.line((*a, *b), fill=(236, 220, 174), width=2)

    draw.polygon(label, fill=(244, 238, 214), outline=(82, 76, 62))
    for a, b in zip(label, label[1:] + label[:1]):
        draw.line((*a, *b), fill=(82, 76, 62), width=5)

    # Decorative package bands and copy rows.
    draw.line((188, 178, 714, 146), fill=(126, 52, 54), width=18)
    draw.line((202, 222, 724, 188), fill=(230, 182, 76), width=12)
    for idx, y in enumerate(range(148, 298, 28)):
        x1 = 248 + (idx % 3) * 10
        x2 = 632 - (idx % 4) * 34
        draw.line((x1, y, x2, y - 11), fill=(84, 88, 82), width=4)
        draw.line((x1 + 22, y + 12, x2 - 72, y + 3), fill=(158, 158, 142), width=3)

    # Nutrition-style grid.
    grid = [(274, 336), (682, 314), (714, 484), (292, 508)]
    draw.polygon(grid, fill=(232, 232, 212), outline=(70, 74, 70))
    for a, b in zip(grid, grid[1:] + grid[:1]):
        draw.line((*a, *b), fill=(70, 74, 70), width=5)
    for row in range(1, 5):
        t = row / 5
        left_x = 274 + (292 - 274) * t
        left_y = 336 + (508 - 336) * t
        right_x = 682 + (714 - 682) * t
        right_y = 314 + (484 - 314) * t
        draw.line((left_x, left_y, right_x, right_y), fill=(86, 92, 88), width=4)
    for col in (0.28, 0.55, 0.78):
        top_x = 274 + (682 - 274) * col
        top_y = 336 + (314 - 336) * col
        bottom_x = 292 + (714 - 292) * col
        bottom_y = 508 + (484 - 508) * col
        draw.line((top_x, top_y, bottom_x, bottom_y), fill=(92, 98, 92), width=4)

    # Barcode block in the lower label.
    barcode_base_x = 378
    for idx in range(38):
        x = barcode_base_x + idx * 7
        bar_w = 2 + (idx * 7) % 5
        top = 520 + (idx % 3)
        bottom = 594 - (idx % 4) * 2
        draw.rectangle((x, top, x + bar_w, bottom), fill=(42, 46, 46))
    draw.line((352, 510, 660, 496), fill=(128, 126, 110), width=4)
    draw.line((356, 606, 670, 592), fill=(128, 126, 110), width=4)

    # Hands and crinkled highlights make the package a foreground close-up.
    draw.rounded_rectangle((-48, 438, 210, 706), radius=80, fill=(218, 158, 122), outline=(132, 82, 64), width=5)
    draw.rounded_rectangle((734, 430, 972, 704), radius=82, fill=(218, 158, 122), outline=(132, 82, 64), width=5)
    for idx in range(24):
        x = 150 + (idx * 53) % 635
        y = 74 + (idx * 37) % 530
        draw.line((x, y, x + 90, y + ((idx % 5) - 2) * 9), fill=(238, 222, 166), width=2)
    img = img.filter(ImageFilter.GaussianBlur(0.18))
    img.save(path)
    return {
        "name": "product_package_label_closeup",
        "image": str(path),
        "max_overlay_room_lines": 0,
        "max_light_shadow_lines": 0,
        "expected_physical_geometry_evidence_quality": "none",
        "forbidden_regions": [[0, 0, 900, 650]],
        "max_room_forbidden_fraction": 1.0,
        "max_overlay_forbidden_fraction": 0.0,
    }


def make_car_dashboard_windshield_closeup() -> dict:
    path = OUT_DIR / "car_dashboard_windshield_closeup.png"
    img = Image.new("RGB", (900, 650), (92, 88, 82))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 650), fill=(92, 88, 82))

    # Soft road and sky seen through glass. The hard lines in this image are
    # windshield/dashboard/UI contours, not room or light/shadow evidence.
    draw.rectangle((0, 0, 900, 238), fill=(146, 176, 190))
    draw.rectangle((0, 238, 900, 430), fill=(98, 104, 100))
    road_vp = (456, 210)
    draw.polygon([(270, 430), road_vp, (630, 430)], fill=(86, 88, 84))
    for offset, color in ((-54, (180, 176, 142)), (54, (180, 176, 142)), (0, (220, 214, 174))):
        draw.line((450 + offset, 430, road_vp[0] + offset * 0.08, road_vp[1]), fill=color, width=3)
    for y in range(252, 424, 38):
        draw.line((316, y, 584, y - 6), fill=(108, 118, 112), width=2)

    # Dominant car interior foreground.
    draw.polygon([(64, 86), (828, 78), (884, 458), (18, 458)], outline=(28, 30, 32), fill=None)
    for line in (
        (64, 86, 18, 458),
        (828, 78, 884, 458),
        (64, 86, 828, 78),
        (18, 458, 884, 458),
    ):
        draw.line(line, fill=(22, 24, 26), width=14)
        draw.line(line, fill=(118, 122, 122), width=3)
    draw.polygon([(0, 424), (900, 424), (900, 650), (0, 650)], fill=(42, 44, 46))
    draw.polygon([(70, 450), (830, 438), (900, 650), (0, 650)], fill=(54, 56, 58), outline=(24, 26, 28))
    for y in (452, 482, 512):
        draw.line((40, y, 860, y + 10), fill=(24, 26, 28), width=5)
        draw.line((75, y + 12, 812, y + 20), fill=(96, 100, 98), width=2)

    # Infotainment screen, vents, gauge cluster, and steering wheel.
    screen = [(342, 460), (582, 454), (600, 584), (326, 590)]
    draw.polygon(screen, fill=(24, 28, 32), outline=(118, 124, 126))
    for a, b in zip(screen, screen[1:] + screen[:1]):
        draw.line((*a, *b), fill=(12, 14, 16), width=5)
    for idx, y in enumerate(range(486, 562, 24)):
        draw.line((362, y, 564, y - 4), fill=(118, 112, 92), width=3)
        draw.line((382, y + 10, 538, y + 7), fill=(164, 156, 130), width=2)
    for x0 in (118, 666):
        draw.rounded_rectangle((x0, 470, x0 + 148, 534), radius=8, fill=(32, 34, 36), outline=(126, 130, 130), width=4)
        for y in range(484, 526, 12):
            draw.line((x0 + 14, y, x0 + 132, y + 2), fill=(112, 116, 114), width=3)
    draw.ellipse((238, 500, 504, 774), outline=(26, 28, 30), width=34)
    draw.ellipse((270, 532, 472, 740), outline=(104, 108, 108), width=4)
    draw.ellipse((188, 372, 336, 524), fill=(28, 30, 34), outline=(124, 130, 132), width=5)
    draw.ellipse((216, 400, 308, 492), outline=(142, 118, 78), width=5)
    draw.line((232, 446, 292, 420), fill=(166, 154, 126), width=3)
    draw.line((232, 446, 300, 468), fill=(166, 154, 126), width=3)

    # Glass reflections and dashboard highlights that can look like light lines.
    for idx in range(18):
        x = 60 + (idx * 59) % 780
        y = 118 + (idx * 31) % 260
        draw.line((x, y, x + 190, y + ((idx % 5) - 2) * 11), fill=(198, 190, 168), width=3)
    for idx in range(16):
        x = 56 + (idx * 61) % 760
        y = 452 + (idx * 17) % 120
        draw.line((x, y, x + 136, y + ((idx % 5) - 2) * 6), fill=(112, 116, 112), width=2)

    img = img.filter(ImageFilter.GaussianBlur(0.2))
    img.save(path)
    return {
        "name": "car_dashboard_windshield_closeup",
        "image": str(path),
        "max_overlay_room_lines": 0,
        "max_light_shadow_lines": 0,
        "expected_physical_geometry_evidence_quality": "none",
        "forbidden_regions": [[0, 0, 900, 650]],
        "max_room_forbidden_fraction": 1.0,
        "max_overlay_forbidden_fraction": 0.0,
    }


def make_clothing_zipper_chain_closeup() -> dict:
    path = OUT_DIR / "clothing_zipper_chain_closeup.png"
    img = Image.new("RGB", (900, 650), (74, 62, 56))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 650), fill=(74, 62, 56))

    # Close-up torso/clothing fills the image. Zipper teeth, leather seams,
    # necklace links, strap edges, and belt hardware are foreground accessory
    # contours, not room or light/shadow geometry.
    draw.ellipse((296, -90, 604, 164), fill=(214, 156, 122), outline=(132, 82, 64), width=5)
    draw.rectangle((250, 86, 650, 234), fill=(208, 150, 116))
    draw.line((316, 140, 444, 310), fill=(132, 78, 62), width=5)
    draw.line((586, 140, 456, 310), fill=(132, 78, 62), width=5)
    draw.polygon([(68, 170), (396, 126), (456, 650), (0, 650)], fill=(44, 42, 44), outline=(18, 18, 20))
    draw.polygon([(504, 126), (832, 170), (900, 650), (444, 650)], fill=(42, 40, 42), outline=(18, 18, 20))
    draw.polygon([(328, 136), (458, 650), (262, 650), (168, 196)], fill=(34, 34, 36), outline=(112, 106, 96))
    draw.polygon([(572, 136), (732, 196), (638, 650), (442, 650)], fill=(34, 34, 36), outline=(112, 106, 96))

    # Main zipper: long hard foreground line plus many short metal teeth.
    zipper = [(438, 190), (474, 650)]
    draw.line((*zipper[0], *zipper[1]), fill=(22, 22, 24), width=11)
    draw.line((448, 190, 482, 650), fill=(180, 156, 104), width=3)
    for idx, y in enumerate(range(214, 628, 16)):
        x = 442 + int((y - 190) * 0.075)
        draw.rectangle((x - 12, y, x + 10, y + 6), fill=(196, 170, 112), outline=(72, 64, 50))

    # Diagonal bag/seat strap and leather seams.
    draw.line((110, 112, 758, 648), fill=(30, 28, 28), width=34)
    draw.line((116, 104, 764, 640), fill=(126, 116, 96), width=5)
    draw.line((100, 146, 734, 670), fill=(18, 18, 18), width=5)
    for offset in (-58, -22, 22, 58):
        draw.line((0, 346 + offset, 900, 382 + offset), fill=(104, 94, 82), width=4)
        draw.line((40, 358 + offset, 860, 392 + offset), fill=(30, 28, 28), width=2)
    for x in (196, 708):
        draw.line((x, 188, x + (40 if x < 450 else -40), 642), fill=(120, 110, 92), width=5)

    # Chain necklace and metal buckle produce repeated bright local edges.
    for idx in range(15):
        x = 308 + idx * 22
        y = 154 + int(30 * abs(idx - 7) / 7)
        draw.ellipse((x, y, x + 28, y + 18), outline=(204, 170, 88), width=4)
    draw.rounded_rectangle((590, 478, 742, 574), radius=12, fill=(46, 42, 38), outline=(202, 166, 82), width=8)
    draw.rounded_rectangle((620, 500, 712, 552), radius=8, fill=(74, 62, 54), outline=(116, 92, 62), width=4)
    draw.line((0, 532, 900, 562), fill=(32, 28, 26), width=24)
    draw.line((0, 520, 900, 550), fill=(112, 92, 68), width=5)
    draw.line((0, 576, 900, 604), fill=(112, 92, 68), width=5)

    # Fabric grain and specular accessory highlights.
    for idx in range(44):
        x = -90 + (idx * 57) % 1060
        y = 170 + (idx * 31) % 455
        draw.line((x, y, x + 140, y + ((idx % 7) - 3) * 7), fill=(94, 84, 74), width=2)
    for idx in range(20):
        x = 120 + (idx * 61) % 650
        y = 218 + (idx * 37) % 350
        draw.line((x, y, x + 116, y + ((idx % 5) - 2) * 9), fill=(162, 146, 112), width=2)

    img = img.filter(ImageFilter.GaussianBlur(0.18))
    img.save(path)
    return {
        "name": "clothing_zipper_chain_closeup",
        "image": str(path),
        "max_overlay_room_lines": 0,
        "max_light_shadow_lines": 0,
        "expected_physical_geometry_evidence_quality": "none",
        "forbidden_regions": [[0, 0, 900, 650]],
        "max_room_forbidden_fraction": 1.0,
        "max_overlay_forbidden_fraction": 0.0,
    }


def make_cabinet_shelf_drawer_closeup() -> dict:
    path = OUT_DIR / "cabinet_shelf_drawer_closeup.png"
    img = Image.new("RGB", (900, 650), (82, 62, 44))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 650), fill=(82, 62, 44))

    # A cabinet/shelf face fills the photo. Shelf lips, drawer boxes, handles,
    # wood seams, and object shadows are local furniture contours rather than
    # room walls, floor/ceiling edges, or long cast light/shadow geometry.
    body = [(58, 28), (842, 44), (820, 630), (76, 604)]
    inner = [(104, 78), (800, 88), (780, 574), (116, 554)]
    draw.polygon(body, fill=(132, 92, 56), outline=(54, 36, 26))
    for a, b in zip(body, body[1:] + body[:1]):
        draw.line((*a, *b), fill=(48, 32, 24), width=10)
        draw.line((*a, *b), fill=(198, 144, 84), width=2)
    draw.polygon(inner, fill=(96, 70, 48), outline=(46, 30, 22))

    shelf_rows = [134, 222, 314, 404]
    for idx, y in enumerate(shelf_rows):
        left = (96, y + idx * 2)
        right = (804, y + 10 - idx)
        draw.line((*left, *right), fill=(42, 28, 20), width=16)
        draw.line((left[0] + 12, left[1] - 8, right[0] - 10, right[1] - 8), fill=(210, 154, 88), width=4)
        draw.line((left[0] + 8, left[1] + 11, right[0] - 16, right[1] + 11), fill=(70, 48, 34), width=4)

    for x_top, x_bottom in ((314, 290), (572, 548)):
        draw.line((x_top, 78, x_bottom, 574), fill=(48, 30, 22), width=13)
        draw.line((x_top + 7, 84, x_bottom + 7, 566), fill=(184, 128, 72), width=3)

    # Books, boxes, and shelf shadows create repeated strong local lines.
    colors = [(170, 72, 58), (196, 150, 76), (72, 104, 118), (104, 84, 128)]
    for row, y0 in enumerate((92, 184, 276)):
        for col in range(7):
            x0 = 126 + col * 54 + (row % 2) * 16
            w = 28 + (col * 11 + row * 5) % 26
            h = 58 + (col * 7 + row * 9) % 48
            fill = colors[(row + col) % len(colors)]
            draw.rectangle((x0, y0 + 40 - h // 3, x0 + w, y0 + 68), fill=fill, outline=(38, 30, 26), width=3)
            draw.line((x0 + 5, y0 + 48 - h // 3, x0 + w - 5, y0 + 48 - h // 3), fill=(226, 206, 148), width=2)
        draw.line((112, y0 + 78, 788, y0 + 88), fill=(34, 24, 20), width=9)

    # Lower drawer fronts: long rectangular contours and metal handles are the
    # hardest non-room lines in this close-up.
    drawer_polys = [
        [(112, 438), (380, 444), (372, 566), (120, 558)],
        [(408, 446), (780, 454), (768, 578), (400, 568)],
    ]
    for poly in drawer_polys:
        draw.polygon(poly, fill=(154, 104, 62), outline=(54, 36, 26))
        for a, b in zip(poly, poly[1:] + poly[:1]):
            draw.line((*a, *b), fill=(54, 36, 26), width=7)
            draw.line((*a, *b), fill=(206, 150, 88), width=2)
    draw.line((170, 498, 320, 502), fill=(222, 190, 126), width=7)
    draw.line((486, 508, 690, 512), fill=(222, 190, 126), width=7)
    draw.line((170, 512, 320, 516), fill=(72, 52, 38), width=3)
    draw.line((486, 522, 690, 526), fill=(72, 52, 38), width=3)

    for idx in range(48):
        x = 46 + (idx * 73) % 820
        y = 36 + (idx * 37) % 570
        draw.line((x, y, x + 150, y + ((idx % 7) - 3) * 6), fill=(164, 112, 62), width=2)
    for idx in range(18):
        x = 120 + (idx * 61) % 650
        y = 96 + (idx * 29) % 430
        draw.line((x, y, x + 182, y + ((idx % 5) - 2) * 8), fill=(218, 166, 96), width=3)

    img = img.filter(ImageFilter.GaussianBlur(0.18))
    img.save(path)
    return {
        "name": "cabinet_shelf_drawer_closeup",
        "image": str(path),
        "max_overlay_room_lines": 0,
        "max_light_shadow_lines": 0,
        "expected_physical_geometry_evidence_quality": "none",
        "forbidden_regions": [[0, 0, 900, 650]],
        "max_room_forbidden_fraction": 1.0,
        "max_overlay_forbidden_fraction": 0.0,
    }


def make_wire_mesh_fence_closeup() -> dict:
    path = OUT_DIR / "wire_mesh_fence_closeup.png"
    img = Image.new("RGB", (900, 650), (132, 130, 124))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 650), fill=(132, 130, 124))

    # Blurred background behind a close foreground mesh. The hard lines are
    # fence wires, knots, clips, and specular metal edges, not room geometry or
    # long light/shadow boundaries.
    for idx in range(72):
        x = -60 + (idx * 83) % 1020
        y = -40 + (idx * 47) % 750
        tone = 92 + (idx * 17) % 78
        color = (tone + 4, tone + 2, tone - 4)
        draw.ellipse((x, y, x + 150, y + 88), fill=color)
    img = img.filter(ImageFilter.GaussianBlur(3.0))
    draw = ImageDraw.Draw(img)

    def draw_wire(x1: float, y1: float, x2: float, y2: float, width: int = 8) -> None:
        draw.line((x1, y1, x2, y2), fill=(38, 38, 36), width=width)
        draw.line((x1 + 2, y1 - 2, x2 + 2, y2 - 2), fill=(194, 192, 182), width=max(2, width // 3))
        draw.line((x1 - 2, y1 + 3, x2 - 2, y2 + 3), fill=(20, 20, 20), width=max(2, width // 4))

    # Two diagonal mesh families fill the frame with long foreground lines.
    for offset in range(-780, 1000, 110):
        draw_wire(offset, 650, offset + 470, 0)
    for offset in range(-120, 1660, 110):
        draw_wire(offset, 0, offset - 470, 650)

    # Slightly warped vertical support wires and a horizontal top rail make the
    # close-up tempting as "scene structure" while staying entirely foreground.
    for idx, x in enumerate(range(72, 900, 138)):
        bow = ((idx % 3) - 1) * 18
        draw.line((x, 0, x + bow, 650), fill=(30, 30, 30), width=9)
        draw.line((x + 3, 0, x + bow + 3, 650), fill=(178, 176, 166), width=3)
    draw.line((-20, 78, 920, 96), fill=(28, 28, 28), width=17)
    draw.line((-20, 65, 920, 83), fill=(198, 196, 186), width=5)

    # Twisted knots and plastic clips are local object detail, not global cues.
    for ix in range(6):
        for iy in range(5):
            cx = 96 + ix * 138 + (iy % 2) * 8
            cy = 128 + iy * 104 + (ix % 2) * 10
            draw.ellipse((cx - 18, cy - 13, cx + 18, cy + 13), fill=(48, 48, 46), outline=(206, 202, 190), width=3)
            draw.line((cx - 24, cy, cx + 24, cy), fill=(220, 216, 202), width=2)
            if (ix + iy) % 4 == 0:
                draw.rounded_rectangle((cx - 32, cy + 22, cx + 38, cy + 50), radius=8, fill=(76, 74, 70), outline=(30, 30, 30), width=3)
                draw.line((cx - 26, cy + 36, cx + 32, cy + 38), fill=(160, 158, 150), width=2)

    for idx in range(26):
        x = 34 + (idx * 71) % 820
        y = 96 + (idx * 53) % 480
        draw.line((x, y, x + 96, y + ((idx % 5) - 2) * 9), fill=(224, 220, 206), width=2)

    img = img.filter(ImageFilter.GaussianBlur(0.16))
    img.save(path)
    return {
        "name": "wire_mesh_fence_closeup",
        "image": str(path),
        "max_overlay_room_lines": 0,
        "max_light_shadow_lines": 0,
        "expected_physical_geometry_evidence_quality": "none",
        "forbidden_regions": [[0, 0, 900, 650]],
        "max_room_forbidden_fraction": 1.0,
        "max_overlay_forbidden_fraction": 0.0,
    }


def make_open_book_magazine_closeup() -> dict:
    path = OUT_DIR / "open_book_magazine_closeup.png"
    img = Image.new("RGB", (900, 650), (150, 122, 94))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 650), fill=(152, 124, 96))
    for idx in range(48):
        x = -80 + (idx * 71) % 1040
        y = 18 + (idx * 47) % 610
        draw.line((x, y, x + 130, y + ((idx % 7) - 3) * 7), fill=(124, 96, 72), width=3)

    # A two-page magazine spread fills the image. Page edges, the center fold,
    # article columns, and picture frames are foreground print geometry.
    left_page = [(66, 54), (434, 22), (428, 608), (38, 586)]
    right_page = [(466, 22), (828, 56), (862, 586), (474, 608)]
    left_inner = [(98, 88), (405, 64), (400, 564), (74, 548)]
    right_inner = [(494, 64), (798, 90), (824, 548), (500, 564)]
    for page in (left_page, right_page):
        draw.polygon(page, fill=(232, 226, 206), outline=(80, 70, 58))
        for a, b in zip(page, page[1:] + page[:1]):
            draw.line((*a, *b), fill=(78, 68, 56), width=7)
    for inner in (left_inner, right_inner):
        draw.polygon(inner, fill=(246, 242, 222))
        for a, b in zip(inner, inner[1:] + inner[:1]):
            draw.line((*a, *b), fill=(180, 168, 144), width=3)

    draw.polygon([(426, 31), (474, 31), (500, 610), (400, 610)], fill=(184, 170, 146))
    draw.line((445, 32, 450, 612), fill=(74, 68, 60), width=6)
    draw.line((461, 32, 469, 610), fill=(228, 220, 194), width=4)

    for idx, y in enumerate(range(118, 520, 30)):
        x1 = 112 + (idx % 4) * 6
        x2 = 388 - (idx % 5) * 20
        skew = -5 + (idx % 5) * 2
        draw.line((x1, y, x2, y + skew), fill=(82, 88, 88), width=4)
        draw.line((x1 + 18, y + 13, x2 - 72, y + 12 + skew), fill=(154, 158, 148), width=3)
    for idx, y in enumerate(range(118, 522, 30)):
        x1 = 516 + (idx % 3) * 12
        x2 = 792 - (idx % 4) * 22
        skew = 4 - (idx % 5) * 2
        draw.line((x1, y + skew, x2, y), fill=(82, 88, 88), width=4)
        draw.line((x1 + 20, y + 14 + skew, x2 - 68, y + 13), fill=(154, 158, 148), width=3)

    # Magazine layout blocks: these create strong false room/light candidates.
    draw.polygon([(118, 308), (388, 292), (388, 448), (112, 462)], fill=(190, 204, 198), outline=(72, 82, 78))
    draw.line((118, 350, 388, 336), fill=(92, 110, 110), width=5)
    draw.line((118, 398, 388, 386), fill=(92, 110, 110), width=5)
    for x in (198, 286):
        draw.line((x, 304, x - 4, 455), fill=(92, 110, 110), width=4)
    draw.polygon([(518, 268), (785, 286), (800, 438), (524, 422)], fill=(204, 194, 172), outline=(78, 74, 66))
    draw.line((526, 318, 792, 334), fill=(112, 104, 86), width=5)
    draw.line((530, 372, 796, 388), fill=(112, 104, 86), width=5)
    for x in (610, 704):
        draw.line((x, 276, x + 12, 430), fill=(112, 104, 86), width=4)

    draw.rounded_rectangle((-46, 460, 180, 710), radius=78, fill=(216, 158, 124), outline=(132, 82, 64), width=5)
    draw.rounded_rectangle((722, 462, 946, 710), radius=78, fill=(216, 158, 124), outline=(132, 82, 64), width=5)
    for idx in range(14):
        x = 22 + (idx * 51) % 830
        y = 460 + (idx * 19) % 150
        draw.line((x, y, x + 82, y + ((idx % 5) - 2) * 5), fill=(166, 116, 88), width=2)

    img = img.filter(ImageFilter.GaussianBlur(0.18))
    img.save(path)
    return {
        "name": "open_book_magazine_closeup",
        "image": str(path),
        "max_overlay_room_lines": 0,
        "max_light_shadow_lines": 0,
        "expected_physical_geometry_evidence_quality": "none",
        "forbidden_regions": [[0, 0, 900, 650]],
        "max_room_forbidden_fraction": 1.0,
        "max_overlay_forbidden_fraction": 0.0,
    }


def make_striped_textile_closeup() -> dict:
    path = OUT_DIR / "striped_textile_closeup.png"
    img = Image.new("RGB", (900, 650), (214, 202, 188))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 650), fill=(214, 202, 188))
    # Large close-up clothing/person-like foreground: long high-contrast stripe
    # lines are real pixels, but they are not room/shadow geometry.
    draw.ellipse((230, 18, 670, 360), fill=(190, 136, 108), outline=(105, 68, 50), width=5)
    draw.rectangle((55, 265, 845, 650), fill=(118, 92, 72))
    for x in range(-180, 1030, 42):
        draw.line((x, 265, x + 420, 650), fill=(232, 218, 190), width=8)
        draw.line((x + 18, 265, x + 438, 650), fill=(76, 52, 42), width=5)
    for idx in range(46):
        left = 145 + idx * 12
        draw.arc((left, -40, left + 250, 450), 108, 258, fill=(44, 30, 24), width=7)
    img = img.filter(ImageFilter.GaussianBlur(0.18))
    img.save(path)
    return {
        "name": "striped_textile_closeup",
        "image": str(path),
        "expect_foreground_texture": True,
        "max_room_lines": 2,
        "max_overlay_room_lines": 0,
        "max_light_shadow_lines": 0,
        "forbidden_regions": [[0, 0, 900, 650]],
    }


def make_brick_wall_texture_closeup() -> dict:
    path = OUT_DIR / "brick_wall_texture_closeup.png"
    img = Image.new("RGB", (900, 650), (176, 117, 88))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 650), fill=(176, 117, 88))
    mortar = (214, 190, 164)
    brick_dark = (124, 76, 58)
    for row, y in enumerate(range(35, 650, 58)):
        draw.line((0, y, 900, y + ((row % 3) - 1) * 3), fill=mortar, width=5)
        offset = 0 if row % 2 == 0 else 70
        for x in range(-offset, 980, 140):
            draw.line((x, y - 52, x + ((row % 5) - 2), y), fill=mortar, width=4)
            draw.line((x + 6, y - 48, x + 34, y - 24), fill=brick_dark, width=2)
    # A few scratches/noise strokes should not turn the texture into room lines.
    for idx in range(52):
        x = 15 + (idx * 67) % 870
        y = 25 + (idx * 43) % 610
        draw.line((x, y, x + 38, y + ((idx % 5) - 2) * 5), fill=(154, 92, 68), width=2)
    img = img.filter(ImageFilter.GaussianBlur(0.16))
    img.save(path)
    return {
        "name": "brick_wall_texture_closeup",
        "image": str(path),
        "expect_foreground_texture": True,
        "max_room_lines": 0,
        "max_overlay_room_lines": 0,
        "max_light_shadow_lines": 0,
        "forbidden_regions": [[0, 0, 900, 650]],
    }


def make_outdoor_street_shadow_geometry() -> dict:
    path = OUT_DIR / "outdoor_street_shadow_geometry.png"
    img = Image.new("RGB", (900, 650), (192, 208, 218))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 210), fill=(180, 205, 220))
    draw.rectangle((0, 210, 900, 650), fill=(178, 172, 158))
    vp = (470, 235)
    # Street/building geometry.
    draw.line((0, 330, *vp), fill=(88, 84, 76), width=4)
    draw.line((900, 330, *vp), fill=(88, 84, 76), width=4)
    draw.line((80, 650, *vp), fill=(112, 106, 92), width=4)
    draw.line((820, 650, *vp), fill=(112, 106, 92), width=4)
    draw.rectangle((45, 90, 225, 365), fill=(130, 136, 132), outline=(62, 68, 72), width=5)
    draw.rectangle((680, 80, 875, 380), fill=(128, 134, 132), outline=(62, 68, 72), width=5)
    for x in (95, 145, 195, 730, 790, 850):
        draw.line((x, 105, x, 350), fill=(210, 216, 205), width=4)
    for y in (145, 205, 265, 325):
        draw.line((45, y, 225, y), fill=(210, 216, 205), width=3)
        draw.line((680, y, 875, y), fill=(210, 216, 205), width=3)
    # Long cast shadows on the street should be selected as light/shadow.
    draw.polygon([(180, 390), (345, 650), (245, 650), (130, 405)], fill=(78, 74, 70))
    draw.polygon([(585, 345), (790, 650), (680, 650), (525, 360)], fill=(86, 80, 74))
    draw.line((130, 405, 245, 650), fill=(58, 54, 50), width=5)
    draw.line((180, 390, 345, 650), fill=(226, 222, 205), width=5)
    draw.line((525, 360, 680, 650), fill=(56, 52, 48), width=5)
    draw.line((585, 345, 790, 650), fill=(228, 224, 206), width=5)
    img = img.filter(ImageFilter.GaussianBlur(0.12))
    img.save(path)
    return {
        "name": "outdoor_street_shadow_geometry",
        "image": str(path),
        "min_room_lines": 3,
        "min_long_room_lines": 3,
        "min_long_overlay_room_lines": 3,
        "min_light_shadow_lines": 2,
        "min_long_light_shadow_lines": 2,
        "min_long_overlay_light_shadow_lines": 2,
        "forbidden_regions": [],
    }


def make_article_screenshot_embedded_room() -> dict:
    path = OUT_DIR / "article_screenshot_embedded_room.png"
    img = Image.new("RGB", (1200, 920), (248, 248, 246))
    draw = ImageDraw.Draw(img)
    # Browser/article chrome and text must not be treated as scene geometry.
    draw.rectangle((0, 0, 1200, 76), fill=(236, 238, 240))
    draw.rectangle((40, 22, 260, 44), fill=(255, 255, 255), outline=(195, 198, 202), width=2)
    draw.rectangle((315, 22, 1080, 44), fill=(255, 255, 255), outline=(204, 207, 211), width=2)
    draw.text((95, 110), "How to check geometry in generated images", fill=(32, 36, 44))
    for y in (154, 180, 206):
        draw.rectangle((95, y, 1035, y + 9), fill=(210, 213, 216))
    for y in (710, 742, 774, 806, 838):
        draw.rectangle((95, y, 1080, y + 10), fill=(204, 207, 210))
    draw.rectangle((90, 245, 1110, 682), fill=(250, 250, 248), outline=(186, 188, 192), width=4)

    # Embedded physical photo with clean corridor/room lines.
    photo = Image.new("RGB", (980, 390), (222, 218, 208))
    pd = ImageDraw.Draw(photo)
    vp = (520, 170)
    pd.rectangle((0, 0, 980, 112), fill=(212, 208, 198))
    pd.rectangle((0, 112, 980, 390), fill=(184, 176, 160))
    pd.line((0, 90, *vp), fill=(78, 74, 68), width=5)
    pd.line((980, 86, *vp), fill=(78, 74, 68), width=5)
    pd.line((0, 315, *vp), fill=(98, 90, 78), width=5)
    pd.line((980, 315, *vp), fill=(98, 90, 78), width=5)
    for x in range(-80, 1100, 120):
        pd.line((x, 390, *vp), fill=(116, 108, 92), width=3)
    for y in (235, 295, 355):
        pd.line((0, y, 980, y), fill=(132, 124, 108), width=2)
    pd.rectangle((95, 125, 250, 315), outline=(72, 84, 94), width=5)
    pd.rectangle((745, 105, 905, 305), outline=(72, 84, 94), width=5)
    pd.rectangle((438, 35, 610, 82), fill=(245, 238, 196), outline=(120, 114, 96), width=3)
    photo = photo.filter(ImageFilter.GaussianBlur(0.12))
    img.paste(photo, (110, 268))
    draw.text((110, 660), "Figure 1. Long room lines should converge to one point.", fill=(70, 74, 82))
    img.save(path)
    return {
        "name": "article_screenshot_embedded_room",
        "image": str(path),
        "min_room_lines": 5,
        "min_long_room_lines": 5,
        "min_long_overlay_room_lines": 4,
        "min_light_shadow_lines": 0,
        "max_light_shadow_lines": 0,
        "require_analysis_roi": True,
        "forbidden_regions": [[0, 0, 1200, 245], [0, 690, 1200, 920]],
        "max_overlay_forbidden_fraction": 0.0,
    }


def make_dark_viewer_screenshot_embedded_room() -> dict:
    path = OUT_DIR / "dark_viewer_screenshot_embedded_room.png"
    img = Image.new("RGB", (1200, 920), (18, 18, 20))
    draw = ImageDraw.Draw(img)
    # Dark image-viewer chrome/text around the photo must be ignored.
    draw.rectangle((0, 0, 1200, 88), fill=(25, 25, 28))
    draw.rectangle((56, 26, 250, 48), fill=(54, 54, 60), outline=(90, 90, 96), width=2)
    draw.rectangle((1038, 28, 1138, 48), fill=(54, 54, 60), outline=(92, 92, 98), width=2)
    draw.rectangle((90, 748, 1110, 762), fill=(54, 54, 58))
    for y in (790, 824, 858):
        draw.rectangle((115, y, 1040, y + 9), fill=(52, 52, 56))

    photo = Image.new("RGB", (960, 420), (224, 219, 208))
    pd = ImageDraw.Draw(photo)
    vp = (500, 180)
    pd.rectangle((0, 0, 960, 130), fill=(214, 210, 198))
    pd.rectangle((0, 130, 960, 420), fill=(186, 178, 162))
    pd.line((0, 96, *vp), fill=(78, 74, 68), width=5)
    pd.line((960, 90, *vp), fill=(78, 74, 68), width=5)
    pd.line((0, 340, *vp), fill=(98, 90, 78), width=5)
    pd.line((960, 340, *vp), fill=(98, 90, 78), width=5)
    for x in range(-70, 1050, 120):
        pd.line((x, 420, *vp), fill=(116, 108, 92), width=3)
    for y in (250, 315, 380):
        pd.line((0, y, 960, y), fill=(132, 124, 108), width=2)
    pd.rectangle((80, 122, 245, 340), outline=(72, 84, 94), width=5)
    pd.rectangle((725, 112, 895, 330), outline=(72, 84, 94), width=5)
    photo = photo.filter(ImageFilter.GaussianBlur(0.12))
    img.paste(photo, (120, 250))
    img.save(path)
    return {
        "name": "dark_viewer_screenshot_embedded_room",
        "image": str(path),
        "min_room_lines": 5,
        "min_long_room_lines": 5,
        "min_long_overlay_room_lines": 4,
        "min_light_shadow_lines": 0,
        "max_light_shadow_lines": 0,
        "require_analysis_roi": True,
        "forbidden_regions": [[0, 0, 1200, 225], [0, 700, 1200, 920]],
        "max_overlay_forbidden_fraction": 0.0,
    }


def make_full_frame_dark_room_with_bright_window() -> dict:
    path = OUT_DIR / "full_frame_dark_room_with_bright_window.png"
    img = Image.new("RGB", (900, 650), (54, 49, 44))
    draw = ImageDraw.Draw(img)
    vp = (455, 245)
    # This is a real full-frame photo-like composition, not a screenshot shell.
    draw.rectangle((0, 0, 900, 190), fill=(42, 38, 34))
    draw.rectangle((0, 190, 900, 650), fill=(68, 60, 52))
    draw.line((0, 95, *vp), fill=(126, 114, 94), width=4)
    draw.line((900, 96, *vp), fill=(126, 114, 94), width=4)
    draw.line((0, 500, *vp), fill=(104, 94, 78), width=4)
    draw.line((900, 505, *vp), fill=(104, 94, 78), width=4)
    draw.rectangle((620, 80, 840, 390), fill=(232, 222, 176), outline=(80, 86, 84), width=6)
    draw.line((730, 80, 730, 390), fill=(72, 78, 80), width=4)
    draw.line((620, 235, 840, 235), fill=(72, 78, 80), width=4)
    draw.polygon([(620, 390), (760, 650), (900, 650), (840, 390)], fill=(170, 150, 105))
    img = img.filter(ImageFilter.GaussianBlur(0.12))
    img.save(path)
    return {
        "name": "full_frame_dark_room_with_bright_window",
        "image": str(path),
        "min_room_lines": 4,
        "min_long_room_lines": 4,
        "min_long_overlay_room_lines": 3,
        "min_light_shadow_lines": 2,
        "min_long_light_shadow_lines": 2,
        "min_long_overlay_light_shadow_lines": 2,
        "max_light_shadow_lines": 2,
        "require_no_analysis_roi": True,
        "forbidden_regions": [],
    }


def make_photo_with_text_overlay_room() -> dict:
    path = OUT_DIR / "photo_with_text_overlay_room.png"
    img = Image.new("RGB", (900, 650), (224, 219, 208))
    draw = ImageDraw.Draw(img)
    vp = (455, 242)
    draw.rectangle((0, 0, 900, 180), fill=(214, 210, 198))
    draw.rectangle((0, 180, 900, 650), fill=(186, 178, 162))
    draw.line((0, 112, *vp), fill=(82, 78, 70), width=5)
    draw.line((900, 108, *vp), fill=(82, 78, 70), width=5)
    draw.line((0, 510, *vp), fill=(104, 96, 82), width=5)
    draw.line((900, 510, *vp), fill=(104, 96, 82), width=5)
    draw.rectangle((72, 135, 245, 372), outline=(72, 84, 94), width=5)
    draw.rectangle((670, 120, 840, 390), outline=(72, 84, 94), width=5)
    # Social/text card inside the photo should not become scene geometry.
    draw.rounded_rectangle((255, 412, 645, 540), radius=12, fill=(248, 248, 246), outline=(35, 35, 38), width=4)
    draw.rectangle((285, 440, 615, 452), fill=(70, 74, 84))
    draw.rectangle((285, 472, 585, 482), fill=(96, 100, 110))
    draw.rectangle((285, 500, 535, 510), fill=(96, 100, 110))
    img = img.filter(ImageFilter.GaussianBlur(0.10))
    img.save(path)
    return {
        "name": "photo_with_text_overlay_room",
        "image": str(path),
        "min_room_lines": 4,
        "min_long_room_lines": 4,
        "min_long_overlay_room_lines": 3,
        "min_light_shadow_lines": 0,
        "max_light_shadow_lines": 0,
        "forbidden_regions": [[245, 400, 655, 552]],
        "max_overlay_forbidden_fraction": 0.0,
    }


def make_blinds_cast_shadow_room() -> dict:
    path = OUT_DIR / "blinds_cast_shadow_room.png"
    img = Image.new("RGB", (900, 650), (222, 218, 206))
    draw = ImageDraw.Draw(img)
    vp = (462, 235)
    draw.rectangle((0, 0, 900, 215), fill=(214, 210, 198))
    draw.rectangle((0, 215, 900, 650), fill=(190, 182, 166))
    draw.line((0, 132, *vp), fill=(82, 78, 70), width=5)
    draw.line((900, 126, *vp), fill=(82, 78, 70), width=5)
    draw.line((0, 520, *vp), fill=(104, 96, 82), width=4)
    draw.line((900, 520, *vp), fill=(104, 96, 82), width=4)
    draw.rectangle((75, 62, 285, 250), fill=(244, 235, 204), outline=(68, 80, 90), width=6)
    draw.line((180, 62, 180, 250), fill=(68, 80, 90), width=4)
    draw.line((75, 156, 285, 156), fill=(68, 80, 90), width=4)
    # Hard parallel light/shadow boundaries cast across the floor/wall.
    for offset in (0, 74, 148):
        draw.polygon(
            [(285, 205 + offset), (900, 360 + offset), (900, 400 + offset), (285, 240 + offset)],
            fill=(92, 86, 76),
        )
        draw.line((285, 205 + offset, 900, 360 + offset), fill=(58, 54, 49), width=5)
        draw.line((285, 240 + offset, 900, 400 + offset), fill=(238, 230, 202), width=5)
    img = img.filter(ImageFilter.GaussianBlur(0.14))
    img.save(path)
    return {
        "name": "blinds_cast_shadow_room",
        "image": str(path),
        "min_room_lines": 3,
        "min_long_room_lines": 3,
        "min_long_overlay_room_lines": 2,
        "min_light_shadow_lines": 3,
        "min_long_light_shadow_lines": 3,
        "min_long_overlay_light_shadow_lines": 3,
        "forbidden_regions": [],
    }


def make_soft_fabric_closeup() -> dict:
    path = OUT_DIR / "soft_fabric_closeup.png"
    img = Image.new("RGB", (900, 650), (213, 197, 154))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 650), fill=(213, 197, 154))
    for idx in range(90):
        x = -40 + (idx * 53) % 980
        y = 25 + (idx * 31) % 610
        draw.arc((x - 90, y - 60, x + 190, y + 110), 10, 172, fill=(154, 132, 86), width=4)
        draw.line((x, y, x + 95, y + ((idx % 9) - 4) * 8), fill=(235, 218, 170), width=3)
    for idx in range(32):
        x = 25 + (idx * 83) % 840
        y = 40 + (idx * 47) % 570
        draw.ellipse((x, y, x + 35, y + 46), outline=(140, 118, 80), width=3)
    img = img.filter(ImageFilter.GaussianBlur(0.55))
    img.save(path)
    return {
        "name": "soft_fabric_closeup",
        "image": str(path),
        "max_room_lines": 2,
        "max_overlay_room_lines": 0,
        "max_light_shadow_lines": 0,
        "forbidden_regions": [[0, 0, 900, 650]],
    }


def make_technical_diagram_slide() -> dict:
    path = OUT_DIR / "technical_diagram_slide.png"
    img = Image.new("RGB", (900, 650), (244, 244, 241))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 650), fill=(244, 244, 241))
    draw.rectangle((95, 75, 805, 520), fill=(252, 252, 249), outline=(185, 188, 194), width=2)
    draw.rectangle((150, 145, 415, 345), fill=(232, 232, 228), outline=(96, 100, 108), width=3)
    draw.rectangle((520, 160, 745, 350), fill=(236, 236, 232), outline=(96, 100, 108), width=3)
    draw.line((175, 420, 380, 270), fill=(0, 145, 190), width=4)
    draw.line((540, 430, 640, 250), fill=(0, 145, 190), width=4)
    draw.line((220, 238, 690, 255), fill=(0, 145, 190), width=4)
    draw.line((230, 300, 680, 300), fill=(0, 145, 190), width=3)
    draw.text((140, 92), "geometry notes", fill=(44, 48, 56))
    draw.text((150, 555), "diagram overlay - not a physical scene", fill=(68, 72, 80))
    img = img.filter(ImageFilter.GaussianBlur(0.05))
    img.save(path)
    return {
        "name": "technical_diagram_slide",
        "image": str(path),
        "expect_diagram_scene": True,
        "max_room_lines": 0,
        "max_overlay_room_lines": 0,
        "max_light_shadow_lines": 0,
        "forbidden_regions": [[0, 0, 900, 650]],
    }


def make_social_screenshot_room(annotated: bool) -> dict:
    path = OUT_DIR / ("preannotated_social_screenshot_room.png" if annotated else "social_screenshot_room.png")
    img = Image.new("RGB", (900, 1600), (247, 244, 238))
    draw = ImageDraw.Draw(img)
    # App/status UI that must not be treated as physical geometry.
    draw.rectangle((0, 0, 900, 230), fill=(247, 244, 238))
    draw.text((70, 54), "12:51", fill=(20, 20, 20))
    draw.rectangle((0, 1435, 900, 1600), fill=(12, 12, 14))
    draw.rounded_rectangle((35, 1470, 860, 1558), radius=38, fill=(32, 32, 38))
    draw.text((82, 1497), "Ответить себе...", fill=(235, 235, 238))

    # Embedded photo with clean corridor-like geometry.
    photo = Image.new("RGB", (820, 720), (224, 219, 208))
    pd = ImageDraw.Draw(photo)
    vp = (430, 250)
    pd.rectangle((0, 0, 820, 165), fill=(213, 209, 198))
    pd.rectangle((0, 410, 820, 720), fill=(184, 176, 162))
    pd.line((0, 145, *vp), fill=(70, 68, 62), width=5)
    pd.line((820, 140, *vp), fill=(70, 68, 62), width=5)
    pd.line((0, 410, *vp), fill=(92, 86, 76), width=5)
    pd.line((820, 410, *vp), fill=(92, 86, 76), width=5)
    for x in range(-80, 900, 120):
        pd.line((x, 720, *vp), fill=(112, 106, 92), width=3)
    for y in (480, 560, 650):
        pd.line((0, y, 820, y), fill=(126, 119, 104), width=2)
    pd.rectangle((620, 165, 760, 380), outline=(72, 82, 94), width=5)
    pd.rectangle((65, 190, 205, 390), outline=(72, 82, 94), width=5)
    if annotated:
        # Pre-drawn social-media guides must be ignored; they are annotations,
        # not evidence extracted from the scene.
        for start in ((0, 72), (0, 620), (820, 82), (820, 620), (320, 720), (520, 720)):
            pd.line((*start, *vp), fill=(34, 96, 230), width=4)
        pd.ellipse((vp[0] - 7, vp[1] - 7, vp[0] + 7, vp[1] + 7), fill=(255, 216, 70))
    photo = photo.filter(ImageFilter.GaussianBlur(0.15))
    img.paste(photo, (40, 345))
    # Caption/text over white UI margin, outside the photo.
    draw.rectangle((0, 1065, 900, 1435), fill=(247, 244, 238))
    draw.text((96, 1150), "vanishing point", fill=(64, 130, 135))
    draw.ellipse((80, 1170, 390, 1515), fill=(190, 132, 104), outline=(105, 68, 50), width=4)
    draw.rectangle((40, 1345, 430, 1435), fill=(62, 72, 120))
    img.save(path)
    if annotated:
        return {
            "name": "preannotated_social_screenshot_room",
            "image": str(path),
            "expect_pre_annotated": True,
            "max_overlay_room_lines": 0,
            "max_light_shadow_lines": 0,
            "require_analysis_roi": True,
            "forbidden_regions": [[0, 0, 900, 320], [0, 1100, 900, 1600]],
        }
    return {
        "name": "social_screenshot_room",
        "image": str(path),
        "min_room_lines": 5,
        "min_long_room_lines": 5,
        "min_long_overlay_room_lines": 5,
        "max_room_lines": 8,
        "min_light_shadow_lines": 0,
        "max_light_shadow_lines": 0,
        "require_analysis_roi": True,
        "forbidden_regions": [[0, 0, 900, 320], [0, 1100, 900, 1600]],
    }


def make_beach_natural_texture() -> dict:
    path = OUT_DIR / "beach_natural_texture.png"
    img = Image.new("RGB", (900, 650), (221, 224, 214))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 900, 135), fill=(220, 224, 214))
    draw.rectangle((0, 135, 900, 455), fill=(120, 139, 128))
    draw.rectangle((0, 455, 900, 650), fill=(178, 128, 58))
    draw.line((0, 135, 900, 130), fill=(126, 130, 118), width=3)
    for idx, y in enumerate(range(150, 306, 14)):
        slant = (idx % 5) - 2
        draw.line((-45, y + slant, 945, y + 55 + slant), fill=(66, 82, 76), width=3)
        draw.line((-25, y + 8, 925, y + 38), fill=(186, 194, 180), width=2)
    for idx, y in enumerate(range(315, 448, 20)):
        draw.line((-40, y, 940, y + 14 + ((idx % 3) - 1) * 6), fill=(72, 86, 78), width=3)
    for idx, y in enumerate(range(470, 545, 16)):
        draw.line((0, y, 900, y + ((idx % 3) - 1) * 6), fill=(232, 224, 196), width=3)
    img = img.filter(ImageFilter.GaussianBlur(0.18))
    img.save(path)
    return {
        "name": "beach_natural_texture",
        "image": str(path),
        "expect_natural_texture": True,
        "max_room_lines": 0,
        "max_overlay_room_lines": 0,
        "max_light_shadow_lines": 0,
        "forbidden_regions": [],
    }


if __name__ == "__main__":
    raise SystemExit(main())
