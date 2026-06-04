from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geo_forensics.config import DATASET_DIR, DOWNLOAD_URLS


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main", action="store_true")
    parser.add_argument("--perspective-fields", action="store_true")
    parser.add_argument("--line-segment", action="store_true")
    parser.add_argument("--object-shadow-kandinsky", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    if args.all or args.main:
        run(
            [
                "huggingface-cli",
                "download",
                DOWNLOAD_URLS["main_dataset_hf"],
                "--repo-type",
                "dataset",
                "--local-dir",
                str(DATASET_DIR / "hf_Projective-Geometry"),
            ]
        )
    if args.all or args.perspective_fields:
        run(["gdown", "--folder", DOWNLOAD_URLS["perspective_fields_dataset"], "-O", str(DATASET_DIR / "downloads" / "perspective_fields")])
    if args.all or args.line_segment:
        run(["gdown", "--folder", DOWNLOAD_URLS["line_segment_dataset"], "-O", str(DATASET_DIR / "downloads" / "line_segment")])
    if args.all or args.object_shadow_kandinsky:
        downloads = DATASET_DIR / "downloads"
        downloads.mkdir(parents=True, exist_ok=True)
        for name in ("Kandinsky_Indoor_OS.zip", "Kandinsky_Outdoor_OS.zip"):
            url = f"https://huggingface.co/datasets/amitabh3/Projective-Geometry-OS/resolve/main/{name}?download=true"
            run(["curl", "-L", url, "-o", str(downloads / name)])
            run(["unzip", "-o", str(downloads / name), "-d", str(DATASET_DIR / "downloads" / name.removesuffix(".zip"))])

    readme = DATASET_DIR / "README_LOCAL.md"
    readme.write_text(
        "# Local Dataset Notes\n\n"
        "Downloads are staged under `dataset/downloads` or `dataset/hf_Projective-Geometry`.\n"
        "Normalize folders to match the paths reported by `python scripts/check_dataset.py --all`.\n",
        encoding="utf-8",
    )
    return 0


def run(command: list[str]) -> None:
    print("+ " + " ".join(command))
    subprocess.run(command, check=True)


if __name__ == "__main__":
    raise SystemExit(main())

