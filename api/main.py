from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from geo_forensics.config import CHECKPOINTS, DEFAULT_MODULES, OUTPUTS_DIR, PROJECT_ROOT


app = FastAPI(title="Geometry-Based AI Image Forensics MVP")
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = PROJECT_ROOT / "web" / "index.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Geometry-Based AI Image Forensics MVP</h1>")


@app.get("/health")
def health() -> dict:
    from geo_forensics.features.shadow_object_masks import ssisv2_config_status
    from geo_forensics.io import resolve_device

    try:
        device_auto = str(resolve_device("auto"))
    except Exception as exc:
        device_auto = f"unavailable: {exc}"
    return {
        "status": "ok",
        "device_auto": device_auto,
        "modules": {
            "line_segment": {
                "checkpoint_combined_exists": CHECKPOINTS["line_segment"]["combined"].exists(),
            },
            "perspective_fields": {
                "checkpoint_combined_exists": CHECKPOINTS["perspective_fields"]["combined"].exists(),
                "feature_extractor_import": _can_import("perspective2d"),
            },
            "vanishing_point": {
                "checkpoint_combined_exists": True,
                "checkpoint_note": "no checkpoint required",
            },
            "lighting_geometry": {
                "checkpoint_combined_exists": True,
                "checkpoint_note": "no checkpoint required",
            },
            "object_shadow": {
                "checkpoint_combined_exists": CHECKPOINTS["object_shadow"]["combined"].exists(),
                "ssis_configured": ssisv2_config_status()["configured"],
            },
            "prequalifier": {
                "checkpoint_combined_exists": CHECKPOINTS["prequalifier"]["combined"].exists(),
            },
        },
    }


@app.post("/analyze")
async def analyze(
    image: UploadFile = File(...),
    category: str = Form("combined"),
    modules: str = Form(",".join(DEFAULT_MODULES)),
    device: str = Form("auto"),
    shadow_mask: UploadFile | None = File(None),
    object_mask: UploadFile | None = File(None),
    auto_masks: str = Form("ssisv2"),
    line_extractor: str = Form("auto"),
) -> dict:
    from geo_forensics.io import parse_modules
    from infer_image import run_inference

    request_id = uuid.uuid4().hex
    request_dir = OUTPUTS_DIR / "api" / request_id
    request_dir.mkdir(parents=True, exist_ok=True)

    image_path = request_dir / safe_name(image.filename or "input.jpg")
    await _save_upload(image, image_path)

    shadow_path = None
    object_path = None
    if shadow_mask is not None and shadow_mask.filename:
        shadow_path = request_dir / safe_name(shadow_mask.filename)
        await _save_upload(shadow_mask, shadow_path)
    if object_mask is not None and object_mask.filename:
        object_path = request_dir / safe_name(object_mask.filename)
        await _save_upload(object_mask, object_path)

    result = run_inference(
        image_path=image_path,
        category=category,
        device_name=device,
        modules=parse_modules(modules),
        output_root=OUTPUTS_DIR / "api",
        output_name=request_id,
        shadow_mask_path=shadow_path,
        object_mask_path=object_path,
        auto_masks=auto_masks,
        line_extractor=line_extractor,
    )
    return result


async def _save_upload(upload: UploadFile, path: Path) -> None:
    with path.open("wb") as f:
        shutil.copyfileobj(upload.file, f)


def safe_name(name: str) -> str:
    return Path(name).name.replace("/", "_").replace("\\", "_")


def _can_import(module_name: str) -> bool:
    try:
        __import__(module_name)
        return True
    except Exception:
        return False
