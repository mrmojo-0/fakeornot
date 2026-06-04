# FakeOrNot: Geometry-Based AI Image Forensics

[![CI](https://github.com/mrmojo-0/fakeornot/actions/workflows/ci.yml/badge.svg)](https://github.com/mrmojo-0/fakeornot/actions/workflows/ci.yml)

FakeOrNot is a local AI-image forensics prototype that checks whether a picture
looks physically plausible. Instead of relying only on pixel texture, it looks
for geometry cues that generative models often get wrong: room lines, vanishing
points, perspective fields, object-shadow consistency, and long light/shadow
boundaries.

The project wraps the CVPR 2024 projective-geometry research code in a usable
single-image CLI, FastAPI service, and browser UI. The main engineering focus is
making the output understandable: the tool returns a verdict, plain-language
reasons, and visual overlays that show what evidence was actually used.

![Projective geometry teaser](assets/teaser.png)

## Why This Project Is Interesting

- **Interpretable AI detection**: every supported module produces structured
  evidence and, when useful, a visual overlay.
- **Geometry-first signals**: the core checks are based on physical scene
  structure rather than only JPEG artifacts or texture fingerprints.
- **Production-shaped MVP**: includes CLI, API, browser UI, Dockerfile, Makefile,
  environment checks, checkpoint checks, and reproducible validation scripts.
- **Robust overlay selection**: the physical-geometry layer is stress-tested
  against common false positives such as receipts, keyboards, clothing seams,
  car dashboards, shelves, and wire mesh.
- **Honest uncertainty**: unavailable checkpoints, low-quality masks, and weak
  geometry are reported explicitly instead of being hidden inside one score.

## Demo Flow

Run the API:

```bash
uvicorn api.main:app --reload
```

Open the UI:

```text
http://127.0.0.1:8000/
```

Upload an image and inspect:

- the final verdict
- module-by-module evidence
- the product-facing `physical_geometry.png` overlay
- technical JSON for debugging

CLI example:

```bash
python infer_image.py \
  --image samples/smoke_room.png \
  --category combined \
  --device cpu \
  --modules vanishing_point,line_segment,perspective_fields,object_shadow \
  --pretty
```

## What The System Checks

| Module | Purpose | Output |
| --- | --- | --- |
| `vanishing_point` | Finds long structural room/light/shadow lines and evaluates convergence. | Physical geometry overlay and cue quality. |
| `line_segment` | Uses line-segment geometry from the projective-geometry model. | Fake probability and line visualizations. |
| `perspective_fields` | Evaluates perspective field consistency. | Field, latitude, gravity, and Grad-CAM overlays. |
| `object_shadow` | Checks object-shadow relationships using manual or SSISv2 masks. | Mask diagnostics and shadow/object evidence. |
| `prequalifier` | Optional pixel baseline from the upstream research repo. | Baseline fake probability. |

## Quick Start

Python 3.11 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
pip install -r requirements.txt
```

Check local environment:

```bash
python scripts/check_env.py
python scripts/check_checkpoints.py --category combined
```

Generate small smoke fixtures and run a minimal inference path:

```bash
python scripts/make_smoke_images.py
python infer_image.py \
  --image samples/smoke_room.png \
  --category combined \
  --device cpu \
  --modules vanishing_point \
  --pretty
```

## Checkpoints And Datasets

Model weights and datasets are intentionally not committed to this repository.
Use the helper scripts:

```bash
python scripts/download_checkpoints.py --all
python scripts/download_datasets.py --main
```

Then verify:

```bash
python scripts/check_checkpoints.py --category combined
python scripts/check_dataset.py --all
```

The system still runs useful no-checkpoint geometry checks through
`vanishing_point`, including the physical-geometry overlay.

## API

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Analyze an image:

```bash
curl -X POST "http://127.0.0.1:8000/analyze" \
  -F "image=@samples/smoke_room.png" \
  -F "category=combined" \
  -F "modules=vanishing_point,line_segment,perspective_fields,object_shadow"
```

Each run writes:

```text
outputs/<image-stem>/result.json
outputs/<image-stem>/summary.txt
outputs/<image-stem>/input.jpg
outputs/<image-stem>/overlays/
```

The most user-facing fields are:

```text
final.user_verdict.title
final.user_verdict.summary
final.user_verdict.primary_reasons
final.user_verdict.counter_evidence
```

## Validation

Core checks used during development:

```bash
python -m py_compile geo_forensics/modules/vanishing_point.py scripts/make_physical_geometry_stress_images.py
python scripts/make_physical_geometry_stress_images.py
python scripts/check_physical_geometry_quality.py --manifest samples/geometry_stress/manifest.json
python scripts/check_physical_geometry_outputs.py 1.png 2.png 3.png 11.jpg 22.jpg --expect-fake
```

The current physical-geometry stress suite contains 47 cases covering both
positive controls and false-positive traps. See [Validation](docs/VALIDATION.md)
for details.

## Repository Map

```text
api/                  FastAPI app and upload endpoint
geo_forensics/        Inference modules, ensemble logic, overlays, IO helpers
web/                  Browser UI served by FastAPI
scripts/              Setup, download, validation, and audit scripts
samples/              Small generated fixtures and stress manifests
assets/               Research/project images used in documentation
third_party/          Optional external integrations, not vendored by default
```

## Engineering Notes

- The default product overlay is intentionally conservative: it should show long
  room/light/shadow geometry, not foreground clutter.
- SSISv2 object-shadow masks are optional and can be excluded when mask quality
  is too low.
- The API and CLI surface module disagreement instead of forcing a false sense
  of certainty.
- Large model weights, datasets, local uploads, and generated outputs are
  ignored by git.

## Attribution

This project builds on the research code from:

> Sarkar, Mai, Mahapatra, Lazebnik, Forsyth, Bhattad. "Shadows Don't Lie and
> Lines Can't Bend! Generative Models don't know Projective Geometry...for now."
> CVPR 2024.

See [Upstream Research](docs/UPSTREAM.md) for citation and scope notes.
