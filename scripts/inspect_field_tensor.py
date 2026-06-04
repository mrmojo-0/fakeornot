from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--field", required=True, type=Path)
    args = parser.parse_args()
    field = torch.load(args.field, map_location="cpu")
    if not isinstance(field, dict):
        print(f"type: {type(field)}")
        return 0
    print(f"keys: {sorted(field.keys())}")
    for key, value in field.items():
        tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
        tensor = tensor.float()
        print(
            f"{key}: shape={list(tensor.shape)} dtype={getattr(value, 'dtype', type(value))} "
            f"min={float(tensor.min()) if tensor.numel() else 'n/a'} "
            f"max={float(tensor.max()) if tensor.numel() else 'n/a'} "
            f"mean={float(tensor.mean()) if tensor.numel() else 'n/a'}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

