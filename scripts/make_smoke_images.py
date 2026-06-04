from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter


SAMPLES = Path("samples")


def main() -> int:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    make_room(SAMPLES / "smoke_room.png")
    make_street(SAMPLES / "smoke_street.png")
    make_shadow(SAMPLES / "smoke_shadow.png", SAMPLES / "smoke_shadow_mask.png", SAMPLES / "smoke_object_mask.png")
    print("Created:")
    for name in ("smoke_room.png", "smoke_street.png", "smoke_shadow.png", "smoke_shadow_mask.png", "smoke_object_mask.png"):
        print(f"- samples/{name}")
    return 0


def make_room(path: Path) -> None:
    img = Image.new("RGB", (512, 512), (232, 229, 221))
    draw = ImageDraw.Draw(img)
    vp = (260, 190)
    draw.rectangle((0, 330, 512, 512), fill=(180, 176, 164))
    for x in range(0, 513, 64):
        draw.line((x, 512, *vp), fill=(82, 78, 70), width=3)
    for y in (250, 300, 360, 430):
        draw.line((0, y, 512, y), fill=(120, 116, 106), width=2)
    draw.rectangle((180, 175, 330, 315), outline=(70, 85, 120), width=5)
    draw.line((180, 175, *vp), fill=(70, 85, 120), width=2)
    draw.line((330, 175, *vp), fill=(70, 85, 120), width=2)
    img.save(path)


def make_street(path: Path) -> None:
    img = Image.new("RGB", (512, 512), (200, 216, 224))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 235, 512, 512), fill=(88, 91, 94))
    draw.polygon([(0, 512), (205, 235), (300, 235), (512, 512)], fill=(62, 66, 68))
    for offset in range(-180, 230, 65):
        draw.line((256 + offset, 512, 252, 235), fill=(240, 214, 70), width=4)
    for x in (30, 120, 380, 455):
        draw.rectangle((x, 90, x + 55, 235), fill=(150, 155, 160))
        for y in range(105, 220, 28):
            draw.rectangle((x + 10, y, x + 45, y + 12), fill=(238, 235, 190))
    img.save(path)


def make_shadow(image_path: Path, shadow_path: Path, object_path: Path) -> None:
    img = Image.new("RGB", (512, 512), (225, 222, 210))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 350, 512, 512), fill=(179, 174, 160))
    draw.ellipse((220, 190, 310, 330), fill=(90, 120, 170))
    draw.rectangle((240, 315, 290, 355), fill=(78, 102, 145))
    draw.polygon([(285, 345), (430, 400), (405, 425), (250, 358)], fill=(96, 91, 86))
    img = img.filter(ImageFilter.GaussianBlur(radius=0.2))
    img.save(image_path)

    shadow = Image.new("L", (512, 512), 0)
    sd = ImageDraw.Draw(shadow)
    sd.polygon([(285, 345), (430, 400), (405, 425), (250, 358)], fill=255)
    shadow.save(shadow_path)

    obj = Image.new("L", (512, 512), 0)
    od = ImageDraw.Draw(obj)
    od.ellipse((220, 190, 310, 330), fill=255)
    od.rectangle((240, 315, 290, 355), fill=255)
    obj.save(object_path)


if __name__ == "__main__":
    raise SystemExit(main())

