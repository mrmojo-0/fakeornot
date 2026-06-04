# Upstream Research

This project builds on the public research repository for:

**Shadows Don't Lie and Lines Can't Bend! Generative Models don't know
Projective Geometry...for now**

Paper:

```bibtex
@InProceedings{Sarkar_2024_CVPR,
    author    = {Sarkar, Ayush and Mai, Hanlin and Mahapatra, Amitabh and Lazebnik, Svetlana and Forsyth, D.A. and Bhattad, Anand},
    title     = {Shadows Don't Lie and Lines Can't Bend! Generative Models don't know Projective Geometry...for now},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2024},
    pages     = {28140-28149}
}
```

Original project page:

```text
https://projective-geometry.github.io/
```

Original codebase:

```text
https://github.com/hanlinm2/projective-geometry
```

## What This Repository Adds

This repository is a product-oriented MVP around the research code:

- arbitrary single-image CLI
- FastAPI upload endpoint
- browser UI
- product-facing verdict object
- overlay URLs and saved output contract
- physical-geometry overlay selection
- stress tests for false-positive foreground geometry
- Docker/Makefile setup helpers

The research models, checkpoints, and datasets remain credited to the upstream
work. Large weights and datasets are intentionally not vendored here.
