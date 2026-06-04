# Architecture

FakeOrNot is organized as a small inference product around geometry-based image
forensics.

## Request Path

```text
image upload / CLI path
        |
        v
infer_image.run_inference
        |
        +-- vanishing_point
        +-- line_segment
        +-- perspective_fields
        +-- object_shadow
        +-- prequalifier
        |
        v
geo_forensics.ensemble.combine_module_results
        |
        v
result.json + summary.txt + overlays
```

## Main Components

- `api/main.py`: FastAPI app, upload handling, static output serving.
- `infer_image.py`: CLI entry point and shared inference orchestration.
- `geo_forensics/modules/`: one module per evidence family.
- `geo_forensics/ensemble.py`: combines module results into a user-facing
  verdict with reasons and counter-evidence.
- `geo_forensics/visualization/`: overlay generation.
- `web/index.html`: single-page UI for uploads, masks, and result inspection.

## Physical Geometry Overlay

The `vanishing_point` module is the most product-visible component. It selects
only evidence that should be meaningful to a user:

- long structural room lines
- long light/shadow boundaries
- scene-scale convergence cues

It suppresses foreground and UI-like false positives:

- keyboards and device grids
- receipts, forms, product labels, and barcodes
- open books and magazine layouts
- clothing seams, belts, zippers, and chains
- car dashboard and windshield frames
- furniture close-ups
- full-frame wire mesh or grille lattices

The goal is not to draw every detected line. The goal is to draw only lines that
are useful physical evidence.

## Output Contract

Every module returns the same structured shape:

- availability and status
- fake/real probability when available
- feature summary
- notes explaining unavailable or weak evidence
- overlay paths and URLs

The ensemble turns those module results into:

- `final.fake_probability`
- `final.label`
- `final.user_verdict`
- plain-language evidence lists

This makes the system suitable for a UI and for automated testing.
