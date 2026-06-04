from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pickle", type=Path, default=Path("dataset/image_path_to_lines.pkl"))
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    data = pickle.load(args.pickle.open("rb"))
    print(f"entries: {len(data)}")
    mins = []
    maxs = []
    shapes = {}
    for index, (path, lines) in enumerate(data.items()):
        arr = np.asarray(lines)
        shapes[str(arr.shape)] = shapes.get(str(arr.shape), 0) + 1
        if arr.size:
            mins.append(float(np.nanmin(arr)))
            maxs.append(float(np.nanmax(arr)))
        if index < args.limit:
            print(f"{path}: shape={arr.shape} min={np.nanmin(arr) if arr.size else 'n/a'} max={np.nanmax(arr) if arr.size else 'n/a'}")
    print(f"shape_counts: {shapes}")
    print(f"global_min: {min(mins) if mins else 'n/a'}")
    print(f"global_max: {max(maxs) if maxs else 'n/a'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

