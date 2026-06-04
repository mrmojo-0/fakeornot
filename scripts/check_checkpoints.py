from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geo_forensics.config import CATEGORIES, CHECKPOINT_DOWNLOAD_KEYS, CHECKPOINTS, DOWNLOAD_URLS, MODULES
from geo_forensics.io import relpath


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", choices=MODULES)
    parser.add_argument("--category", choices=CATEGORIES)
    args = parser.parse_args()

    modules = [args.module] if args.module else list(MODULES)
    categories = [args.category] if args.category else list(CATEGORIES)
    missing = False
    for module in modules:
        if module not in CHECKPOINTS:
            print(f"[OK] {module}: no checkpoint required")
            continue
        for category in categories:
            path = CHECKPOINTS[module][category]
            if path.exists():
                print(f"[OK] {module} {category}: {relpath(path)}")
            else:
                missing = True
                download_url = DOWNLOAD_URLS[CHECKPOINT_DOWNLOAD_KEYS[module]]
                print(f"[MISSING] {module} {category}: {relpath(path)}")
                print(f"          Download: {download_url}")
                print(f"          Expected path: {relpath(path)}")
                print(f"          Or run: python scripts/download_checkpoints.py --module {module}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
