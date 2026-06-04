from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image, ImageDraw


def _as_channel_tensor(field_tensor: torch.Tensor) -> torch.Tensor:
    tensor = field_tensor.detach().cpu()
    if tensor.ndim == 4:
        tensor = tensor[0]
    return tensor.float()


def save_perspective_overlay(field_tensor: torch.Tensor, output_path: Path, render_size: int = 768) -> None:
    tensor = _as_channel_tensor(field_tensor)
    if tensor.shape[0] < 3:
        pad = torch.zeros((3 - tensor.shape[0], *tensor.shape[-2:]))
        tensor = torch.cat([tensor, pad], dim=0)
    tensor = tensor[:3]
    min_val = tensor.amin(dim=(1, 2), keepdim=True)
    max_val = tensor.amax(dim=(1, 2), keepdim=True)
    tensor = (tensor - min_val) / (max_val - min_val + 1e-6)
    array = (tensor.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype("uint8")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).resize((render_size, render_size), Image.Resampling.BILINEAR).save(output_path)


def save_latitude_heatmap(field_tensor: torch.Tensor, output_path: Path, render_size: int = 768) -> None:
    tensor = _as_channel_tensor(field_tensor)
    latitude = tensor[0].clamp(-1, 1)
    normalized = ((latitude + 1.0) / 2.0).numpy()
    red = (normalized * 255).clip(0, 255).astype("uint8")
    blue = ((1.0 - normalized) * 255).clip(0, 255).astype("uint8")
    green = ((1.0 - abs(normalized - 0.5) * 2.0) * 210).clip(0, 255).astype("uint8")
    array = torch.stack(
        [torch.from_numpy(red), torch.from_numpy(green), torch.from_numpy(blue)],
        dim=-1,
    ).numpy()
    image = Image.fromarray(array).resize((render_size, render_size), Image.Resampling.BILINEAR)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def save_gravity_overlay(
    image_path: Path,
    field_tensor: torch.Tensor,
    output_path: Path,
    render_size: int = 768,
    stride: int = 64,
) -> None:
    tensor = _as_channel_tensor(field_tensor)
    image = Image.open(image_path).convert("RGBA").resize((render_size, render_size))
    image.alpha_composite(Image.new("RGBA", image.size, (0, 0, 0, 42)))
    draw = ImageDraw.Draw(image, "RGBA")
    if tensor.shape[0] >= 3:
        gx = tensor[1]
        gy = tensor[2]
        source_h, source_w = gx.shape[-2:]
        for y in range(stride // 2, render_size, stride):
            for x in range(stride // 2, render_size, stride):
                sx = min(source_w - 1, max(0, int(x / render_size * source_w)))
                sy = min(source_h - 1, max(0, int(y / render_size * source_h)))
                vx = float(gx[sy, sx])
                vy = float(gy[sy, sx])
                norm = max((vx * vx + vy * vy) ** 0.5, 1e-6)
                vx /= norm
                vy /= norm
                length = stride * 0.34
                x2 = x + vx * length
                y2 = y + vy * length
                draw.line((x, y, x2, y2), fill=(0, 229, 255, 230), width=max(2, render_size // 220))
                head = max(5, render_size // 95)
                draw.ellipse((x2 - head / 2, y2 - head / 2, x2 + head / 2, y2 + head / 2), fill=(255, 238, 88, 225))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output_path)
