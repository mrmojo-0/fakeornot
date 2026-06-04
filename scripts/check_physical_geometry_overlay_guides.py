#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from geo_forensics.visualization.physical_geometry_overlay import split_segment_outside_boxes


def main() -> int:
    line = np.asarray([0.0, 50.0, 100.0, 50.0], dtype=float)
    boxes = np.asarray([[40.0, 20.0, 60.0, 80.0]], dtype=float)
    segments = split_segment_outside_boxes(line, boxes, min_length=5.0)
    if len(segments) != 2:
        print(f"FAIL: expected 2 visible guide segments, got {len(segments)}")
        return 1
    for segment in segments:
        midpoint_x = 0.5 * (segment[0] + segment[2])
        midpoint_y = 0.5 * (segment[1] + segment[3])
        if 40.0 <= midpoint_x <= 60.0 and 20.0 <= midpoint_y <= 80.0:
            print(f"FAIL: guide segment still crosses foreground box: {segment}")
            return 1

    short = split_segment_outside_boxes(line, boxes, min_length=1000.0)
    if short:
        print("FAIL: min_length should suppress tiny visible guide fragments")
        return 1

    print("OK: physical geometry guide lines are clipped around foreground boxes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
