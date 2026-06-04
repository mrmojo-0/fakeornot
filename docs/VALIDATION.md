# Validation

This repository includes synthetic and local validation scripts for the
geometry-overlay layer. The checks are designed to catch the specific failure
mode where a detector draws visually impressive but meaningless foreground
lines.

## Stress Suite

Generate the suite:

```bash
python scripts/make_physical_geometry_stress_images.py
```

Run validation:

```bash
python scripts/check_physical_geometry_quality.py \
  --manifest samples/geometry_stress/manifest.json
```

Current suite size: 47 cases.

The suite includes positive controls:

- clean room geometry
- room windows and doorways
- sunlight and cast-shadow geometry
- outdoor street perspective
- mirrored room reflection

It also includes false-positive traps:

- foreground clothing seams, zippers, belts, and chains
- cabinet/shelf/drawer close-ups
- wire mesh and grille lattices
- receipts, forms, product labels, and barcodes
- documents, books, and magazine layouts
- keyboard/device grids
- car dashboard and windshield frames
- fabric, brick, beach, and natural texture

## Public Overlay Contract

The UI should expose only the product-facing physical-geometry overlay as the
main analysis overlay. Technical overlays can still exist for debugging.

```bash
python scripts/check_physical_geometry_outputs.py \
  1.png 2.png 3.png 11.jpg 22.jpg \
  --expect-fake
```

## Gallery Audit

For visual review:

```bash
python scripts/audit_physical_geometry_gallery.py \
  samples/geometry_stress \
  1.png 2.png 3.png 11.jpg 22.jpg \
  --output-dir outputs/gallery_audit \
  --max-images 120
```

This writes:

```text
outputs/gallery_audit/report.json
outputs/gallery_audit/contact_sheet.jpg
```

## Lightweight CI

The GitHub workflow intentionally does not download model weights. It validates
syntax, JSON manifests, and core script importability without requiring GPU or
large artifacts.
