from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geo_forensics.config import CHECKPOINT_DOWNLOAD_KEYS, CHECKPOINTS, DOWNLOAD_URLS, MODULES
from geo_forensics.io import relpath


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", choices=MODULES)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    modules = list(MODULES) if args.all or not args.module else [args.module]

    for module in modules:
        if module not in CHECKPOINT_DOWNLOAD_KEYS:
            print(f"Skipping {module}: no checkpoint download required")
            continue
        target_dir = next(iter(CHECKPOINTS[module].values())).parent
        target_dir.mkdir(parents=True, exist_ok=True)
        url = DOWNLOAD_URLS[CHECKPOINT_DOWNLOAD_KEYS[module]]
        print(f"Downloading {module} checkpoints to {relpath(target_dir)}")
        print(f"Source: {url}")
        command = ["gdown", "--folder", url, "-O", str(target_dir)]
        try:
            subprocess.run(command, check=True)
        except FileNotFoundError:
            print("gdown is not installed. Install it with: pip install gdown")
            return 1
        except subprocess.CalledProcessError as exc:
            print(f"gdown failed with exit code {exc.returncode}. Manual download URL: {url}")
            return exc.returncode
        normalize_checkpoint_dir(target_dir, set(path.name for path in CHECKPOINTS[module].values()))

    return subprocess.call([sys.executable, "scripts/check_checkpoints.py"])


def normalize_checkpoint_dir(target_dir: Path, expected_names: set[str]) -> None:
    for expected in expected_names:
        if (target_dir / expected).exists():
            continue
        matches = list(target_dir.rglob(expected))
        if matches:
            shutil.move(str(matches[0]), str(target_dir / expected))


if __name__ == "__main__":
    raise SystemExit(main())
