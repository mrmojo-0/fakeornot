from __future__ import annotations

import importlib
import platform
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


CORE = {
    "torch": "torch",
    "torchvision": "torchvision",
    "PIL": "PIL",
    "cv2": "cv2",
    "numpy": "numpy",
    "pandas": "pandas",
    "sklearn": "sklearn",
    "matplotlib": "matplotlib",
    "fastapi": "fastapi",
}
OPTIONAL = {
    "PerspectiveFields": "perspective2d",
    "DeepLSD": "deeplsd",
}


def main() -> int:
    print(f"Python: {platform.python_version()} ({sys.executable})")
    print(f"OS: {platform.platform()} {platform.machine()}")

    missing_core: list[str] = []
    torch_module = None
    for label, module_name in CORE.items():
        module = _try_import(module_name)
        if module is None:
            print(f"{label}: missing")
            missing_core.append(label)
        else:
            version = getattr(module, "__version__", "ok")
            print(f"{label}: {version}")
            if label == "torch":
                torch_module = module

    if torch_module is not None:
        print(f"Torch CUDA available: {bool(torch_module.cuda.is_available())}")
        mps_built = bool(getattr(torch_module.backends, "mps", None) and torch_module.backends.mps.is_built())
        mps_available = bool(getattr(torch_module.backends, "mps", None) and torch_module.backends.mps.is_available())
        print(f"Torch MPS built: {mps_built}")
        print(f"Torch MPS available: {mps_available}")

    for label, module_name in OPTIONAL.items():
        module = _try_import(module_name)
        if module is None:
            if label == "DeepLSD":
                print("DeepLSD: missing, OpenCV LSD fallback available if cv2 supports it")
            else:
                print(f"{label}: missing")
        else:
            print(f"{label}: {getattr(module, '__version__', 'ok')}")

    try:
        from geo_forensics.features.shadow_object_masks import ssisv2_config_status

        ssis_status = ssisv2_config_status()
        print(f"SSISv2 configured: {ssis_status['configured']}")
        print(f"SSISv2 repo: {ssis_status['SSIS_REPO_DIR']}")
        print(f"SSISv2 checkpoint exists: {ssis_status['model_exists']}")
    except Exception as exc:
        print(f"SSISv2 status check failed: {exc}")

    return 1 if missing_core else 0


def _try_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


if __name__ == "__main__":
    raise SystemExit(main())
