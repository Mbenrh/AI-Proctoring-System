# Release provenance and third-party review

This document records items that require attribution or license review before public release.
It does not grant redistribution rights.

## Dependency groups

- FastAPI, Uvicorn, SQLAlchemy, Alembic, psycopg, and python-multipart are declared in `requirements-api.txt`.
- Vision dependencies include OpenCV and MediaPipe and are declared in `vision/requirements.txt`.
- The standalone dashboard uses React, Vite, TypeScript, and package dependencies declared in `frontend/package.json`.
- GazeMap uses PyTorch and MediaPipe dependencies declared in `external/GazeMap/requirements.txt`.

Third-party package licenses must be preserved according to each package's distribution terms. Dependency lockfiles and manifests are not license reviews.

## Datasets

The following assets are not public-release candidates until their original terms are independently verified:

- 300W-LP
- AFLW2000-3D
- MPIIGaze
- Any derived face crops, participant images, labels, splits, or manifests

No dataset redistribution is approved by this project documentation.

## Model and weight assets

Keep private:

- YuNet and other face-detection weights
- head-pose checkpoints
- gaze/checkpoint models
- GazeMap `.pt` model files
- calibration and face-embedding artifacts

GazeMap code declares Apache 2.0 and retains its existing `LICENSE` and `NOTICE` files. Its trained models are described as CC BY-NC-SA 4.0 and are not commercially approved.

## Django face prototype

The separate Django face-profile prototype remains private. It stores encrypted face embeddings and must not be published with database records, uploads, known-face collections, or encryption keys.

## Attribution

Before release, add or preserve:

- GazeMap author and NOTICE attribution
- upstream dataset citations
- Apache/CC notices applicable to included source and data
- third-party package notices required by dependency licenses
- academic citations for published vision methods

No project-level license should be added until the owner approves a specific license.
