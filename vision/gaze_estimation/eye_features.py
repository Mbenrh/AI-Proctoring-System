"""MediaPipe Face Mesh eye and iris feature extraction.

Compatible with mediapipe 0.10.21 legacy FaceMesh API.
Coordinates are measured from the image passed to FaceMesh. If the webcam
preview is mirrored, pass the mirrored frame consistently during calibration
and inference.
"""
from __future__ import annotations
import numpy as np

RIGHT_EYE = {
    "corners": (33, 133), "upper": (160, 158), "lower": (144, 153),
    "ear_pairs": ((160, 144), (158, 153)), "iris": (468, 469, 470, 471, 472),
}
LEFT_EYE = {
    "corners": (362, 263), "upper": (385, 387), "lower": (380, 373),
    "ear_pairs": ((385, 380), (387, 373)), "iris": (473, 474, 475, 476, 477),
}


def _point(landmarks, idx: int, width: int, height: int) -> np.ndarray:
    lm = landmarks[idx]
    return np.array([lm.x * width, lm.y * height], dtype=np.float32)


def _eye_features(landmarks, spec, width: int, height: int):
    corners = [_point(landmarks, i, width, height) for i in spec["corners"]]
    upper = [_point(landmarks, i, width, height) for i in spec["upper"]]
    lower = [_point(landmarks, i, width, height) for i in spec["lower"]]
    iris = np.mean([_point(landmarks, i, width, height) for i in spec["iris"]], axis=0)

    x0, x1 = sorted([p[0] for p in corners])
    y0 = float(np.mean([p[1] for p in upper]))
    y1 = float(np.mean([p[1] for p in lower]))
    # Use min/max to tolerate small landmark ordering differences.
    y_min, y_max = min(y0, y1), max(y0, y1)
    eye_w, eye_h = x1 - x0, y_max - y_min
    if eye_w < 3.0 or eye_h < 2.0:
        return None

    h = float((iris[0] - x0) / eye_w)
    v = float((iris[1] - y_min) / eye_h)
    h = float(np.clip(h, -0.25, 1.25))
    v = float(np.clip(v, -0.25, 1.25))

    horizontal = float(np.linalg.norm(corners[0] - corners[1]))
    if horizontal < 2.0:
        return None
    vertical = [float(np.linalg.norm(_point(landmarks, a, width, height) -
                                     _point(landmarks, b, width, height)))
                for a, b in spec["ear_pairs"]]
    ear = float(np.mean(vertical) / horizontal)
    return np.array([h, v], dtype=np.float32), ear, iris


class EyeFeatureExtractor:
    """Extract per-eye and combined normalized iris positions plus EAR."""
    def __init__(self, max_eye_disagreement: float = 0.20):
        self.max_eye_disagreement = float(max_eye_disagreement)

    def extract(self, face_landmarks, width: int, height: int) -> dict:
        landmarks = face_landmarks.landmark if hasattr(face_landmarks, "landmark") else face_landmarks
        right = _eye_features(landmarks, RIGHT_EYE, width, height)
        left = _eye_features(landmarks, LEFT_EYE, width, height)
        if right is None or left is None:
            return {"gaze": None, "right_gaze": None, "left_gaze": None,
                    "disagreement": None, "ear": None, "right_ear": None, "left_ear": None,
                    "iris_centers": []}
        rg, re, ri = right
        lg, le, li = left
        disagreement = float(np.linalg.norm(rg - lg))
        gaze = (rg + lg) / 2.0 if disagreement <= self.max_eye_disagreement else None
        return {"gaze": gaze, "right_gaze": rg, "left_gaze": lg,
                "disagreement": disagreement, "ear": (re + le) / 2.0,
                "right_ear": re, "left_ear": le, "iris_centers": [ri, li]}
