from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geo_forensics.config import DATASET_REQUIREMENTS, DOWNLOAD_URLS, MODULES
from geo_forensics.io import relpath


DATASET_SOURCES = {
    "prequalifier": DOWNLOAD_URLS["main_dataset_hf"],
    "perspective_fields": DOWNLOAD_URLS["perspective_fields_dataset"],
    "line_segment": DOWNLOAD_URLS["line_segment_dataset"],
    "object_shadow": DOWNLOAD_URLS["object_shadow_dataset_hf"],
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", choices=MODULES)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    modules = list(DATASET_REQUIREMENTS) if args.all or not args.module else [args.module]
    missing = False
    for module in modules:
        print(f"{module}:")
        for path in DATASET_REQUIREMENTS[module]:
            if path.exists():
                print(f"  [OK] {relpath(path)}")
            else:
                missing = True
                print(f"  [MISSING] {relpath(path)}")
                print(f"            Source: {DATASET_SOURCES[module]}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())

