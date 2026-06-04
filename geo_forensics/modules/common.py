from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import Iterator

import torch

from geo_forensics.config import PROJECT_ROOT
from geo_forensics.io import relpath


@contextlib.contextmanager
def import_from(module_dir: Path) -> Iterator[None]:
    path = str(module_dir)
    sys.path.insert(0, path)
    try:
        yield
    finally:
        try:
            sys.path.remove(path)
        except ValueError:
            pass


def load_state_dict_cpu(model: torch.nn.Module, checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    state = torch.load(checkpoint_path, map_location=torch.device("cpu"))
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def checkpoint_missing_result(checkpoint_path: Path, module_name: str, extra_note: str | None = None):
    from geo_forensics.config import CHECKPOINT_DOWNLOAD_KEYS, DOWNLOAD_URLS
    from geo_forensics.types import unavailable_result

    key = CHECKPOINT_DOWNLOAD_KEYS[module_name]
    notes = [
        f"Missing checkpoint: {relpath(checkpoint_path)}",
        f"Download: {DOWNLOAD_URLS[key]}",
        f"Expected final path: {relpath(checkpoint_path)}",
        f"Or run: python scripts/download_checkpoints.py --module {module_name}",
    ]
    if extra_note:
        notes.append(extra_note)
    return unavailable_result("checkpoint_missing", relpath(checkpoint_path), notes)


def mps_retry_note(device: torch.device) -> str | None:
    if device.type == "mps":
        return "MPS failed for this operation. Rerun with --device cpu."
    return None

