"""Robust five-point gaze calibration and JSON persistence."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

DIRECTIONS = ("CENTER", "UP", "DOWN", "LEFT", "RIGHT")

class GazeCalibrator:
    def __init__(self, min_samples: int = 20, max_mean_std: float = 0.045):
        self.min_samples = int(min_samples)
        self.max_mean_std = float(max_mean_std)
        self.samples = {name: [] for name in DIRECTIONS}

    def add(self, direction: str, gaze) -> None:
        name = direction.upper()
        if name not in self.samples:
            raise ValueError(f"Unknown direction: {direction}")
        point = np.asarray(gaze, dtype=np.float32)
        if point.shape != (2,) or not np.all(np.isfinite(point)):
            raise ValueError("gaze must be a finite [horizontal, vertical] pair")
        self.samples[name].append(point)

    def clear(self) -> None:
        self.samples = {name: [] for name in DIRECTIONS}

    def build(self) -> dict:
        result = {}
        for name in DIRECTIONS:
            points = np.asarray(self.samples[name], dtype=np.float32)
            if len(points) < self.min_samples:
                raise ValueError(f"{name}: need {self.min_samples} samples; got {len(points)}")
            median = np.median(points, axis=0)
            spread = float(np.mean(np.std(points, axis=0)))
            if spread > self.max_mean_std:
                raise ValueError(f"{name}: samples unstable (spread={spread:.4f})")
            result[name] = median.astype(float).tolist()
        # Do not impose assumed signs for LEFT/RIGHT: labels are collected from
        # the user's actual mirrored/unmirrored camera view.
        for a, b in (("CENTER", "UP"), ("CENTER", "DOWN"),
                     ("CENTER", "LEFT"), ("CENTER", "RIGHT")):
            if np.linalg.norm(np.asarray(result[a]) - np.asarray(result[b])) < 0.025:
                raise ValueError(f"{a} and {b} are too similar; repeat those calibration points")
        return result


def save_calibration(calibration: dict, path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    return target


def load_calibration(path) -> dict:
    target = Path(path)
    if not target.exists():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        result = {}
        for name in DIRECTIONS:
            point = np.asarray(raw[name], dtype=np.float32)
            if point.shape != (2,) or not np.all(np.isfinite(point)):
                return {}
            result[name] = point.tolist()
        return result
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return {}
