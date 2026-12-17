
from pathlib import Path

import numpy as np
from scipy.io import loadmat

DATASET_DIR = (
    Path(__file__).resolve().parents[1]
    / "datasets"
    / "300W_LP"
    / "300W_LP"
)


def test_annotation_contains_pose_parameters():
    mat_file = next(
        p for p in DATASET_DIR.rglob("*.mat")
        if "landmarks" not in p.parts
    )

    data = loadmat(mat_file)

    assert "Pose_Para" in data

    pose = data["Pose_Para"]

    assert pose.shape == (1, 7)
    assert np.isfinite(pose).all()


def test_annotation_contains_68_landmarks():
    mat_file = next(
        p for p in DATASET_DIR.rglob("*.mat")
        if "landmarks" not in p.parts
    )

    data = loadmat(mat_file)
    landmarks = data["pt2d"]

    assert landmarks.shape == (2, 68)
    assert np.isfinite(landmarks).all()


def test_annotation_has_matching_image():
    mat_file = next(
        p for p in DATASET_DIR.rglob("*.mat")
        if "landmarks" not in p.parts
    )

    image_file = mat_file.with_suffix(".jpg")

    assert image_file.exists()
