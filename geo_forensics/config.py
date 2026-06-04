from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "dataset"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SAMPLES_DIR = PROJECT_ROOT / "samples"

CATEGORIES = ("indoor", "outdoor", "combined")
MODULES = ("vanishing_point", "line_segment", "perspective_fields", "lighting_geometry", "object_shadow", "prequalifier")
DEFAULT_MODULES = ("vanishing_point", "line_segment", "perspective_fields", "object_shadow", "prequalifier")
GEOMETRY_MODULES = DEFAULT_MODULES

CHECKPOINTS = {
    "prequalifier": {
        "indoor": PROJECT_ROOT / "prequalifier" / "checkpoints" / "Prequalifier_indoor.pt",
        "outdoor": PROJECT_ROOT / "prequalifier" / "checkpoints" / "Prequalifier_outdoor.pt",
        "combined": PROJECT_ROOT / "prequalifier" / "checkpoints" / "Prequalifier_combined.pt",
    },
    "perspective_fields": {
        "indoor": PROJECT_ROOT / "perspective_fields" / "checkpoints" / "Fields_indoor.pt",
        "outdoor": PROJECT_ROOT / "perspective_fields" / "checkpoints" / "Fields_outdoor.pt",
        "combined": PROJECT_ROOT / "perspective_fields" / "checkpoints" / "Fields_combined.pt",
    },
    "line_segment": {
        "indoor": PROJECT_ROOT / "line_segment" / "checkpoints" / "Lines_indoor.pt",
        "outdoor": PROJECT_ROOT / "line_segment" / "checkpoints" / "Lines_outdoor.pt",
        "combined": PROJECT_ROOT / "line_segment" / "checkpoints" / "Lines_combined.pt",
    },
    "object_shadow": {
        "indoor": PROJECT_ROOT / "object_shadow" / "checkpoints" / "ShadowObject_indoor.pth",
        "outdoor": PROJECT_ROOT / "object_shadow" / "checkpoints" / "ShadowObject_outdoor.pth",
        "combined": PROJECT_ROOT / "object_shadow" / "checkpoints" / "ShadowObject_combined.pth",
    },
}

DOWNLOAD_URLS = {
    "prequalifier_checkpoints": "https://drive.google.com/drive/folders/1QGQm9SjJ2SyB0FJObOsS2tpVULyHXMCZ?usp=share_link",
    "perspective_fields_checkpoints": "https://drive.google.com/drive/folders/1vRlOyXRVdS9lKseOmc1SwQl1YX5QBirk?usp=share_link",
    "line_segment_checkpoints": "https://drive.google.com/drive/folders/1y-NThQQGo4_TH2QExjoRwnonG1RQYXGd?usp=share_link",
    "object_shadow_checkpoints": "https://drive.google.com/drive/folders/1pg6pW1A7n-UGb0HXkm0a8p0HDkc79sDS?usp=sharing",
    "main_dataset_hf": "amitabh3/Projective-Geometry",
    "hq_dataset_hf": "amitabh3/Projective-Geometry-1024",
    "object_shadow_dataset_hf": "amitabh3/Projective-Geometry-OS",
    "perspective_fields_dataset": "https://drive.google.com/drive/folders/11qFetXbFGnww5ZC_TOn7Jd5rt-TZ9MQr",
    "line_segment_dataset": "https://drive.google.com/drive/folders/1VWXUlk8O4XEhRBR1-o-mJPjwFfHIU1af?usp=share_link",
}

CHECKPOINT_DOWNLOAD_KEYS = {
    "prequalifier": "prequalifier_checkpoints",
    "perspective_fields": "perspective_fields_checkpoints",
    "line_segment": "line_segment_checkpoints",
    "object_shadow": "object_shadow_checkpoints",
}

DATASET_REQUIREMENTS = {
    "prequalifier": [
        DATASET_DIR / "Kandinsky_Indoor",
        DATASET_DIR / "Kandinsky_Outdoor",
    ],
    "perspective_fields": [
        DATASET_DIR / "Kandinsky_Indoor_Fields",
        DATASET_DIR / "Kandinsky_Outdoor_Fields",
    ],
    "line_segment": [
        DATASET_DIR / "image_path_to_lines.pkl",
        DATASET_DIR / "all_outdoor_problem_paths.pkl",
    ],
    "object_shadow": [
        DATASET_DIR / "Kandinsky_Indoor_shadow",
        DATASET_DIR / "Kandinsky_Indoor_object",
        DATASET_DIR / "Kandinsky_Outdoor_shadow",
        DATASET_DIR / "Kandinsky_Outdoor_object",
    ],
}
