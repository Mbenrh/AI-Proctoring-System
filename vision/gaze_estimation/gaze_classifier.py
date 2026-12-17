"""Nearest-reference gaze classification with temporal smoothing."""
from collections import deque
import numpy as np

class GazeClassifier:
    def __init__(self, calibration: dict, window: int = 5,
                 max_distance: float = 0.16, min_margin: float = 0.008):
        self.calibration = {k: np.asarray(v, dtype=np.float32)
                            for k, v in calibration.items()}
        self.history = deque(maxlen=max(1, int(window)))
        self.max_distance = float(max_distance)
        self.min_margin = float(min_margin)

    def reset(self):
        self.history.clear()

    def update(self, gaze):
        if gaze is None or len(self.calibration) != 5:
            self.reset()
            return "UNAVAILABLE", None, {}
        point = np.asarray(gaze, dtype=np.float32)
        if point.shape != (2,) or not np.all(np.isfinite(point)):
            self.reset()
            return "UNAVAILABLE", None, {}
        self.history.append(point)
        smoothed = np.median(np.asarray(self.history), axis=0)
        distances = {name: float(np.linalg.norm(smoothed - ref))
                     for name, ref in self.calibration.items()}
        ordered = sorted(distances.items(), key=lambda item: item[1])
        if ordered[0][1] > self.max_distance:
            label = "UNCERTAIN"
        elif len(ordered) > 1 and ordered[1][1] - ordered[0][1] < self.min_margin:
            label = "UNCERTAIN"
        else:
            label = ordered[0][0]
        return label, smoothed, distances
