
from collections import deque
from statistics import mean, pstdev

from vision.pipeline.observations import FrameObservation


class CalibrationManager:
    """
    Collects stable neutral observations before calibrating
    head-pose and gaze detectors.

    Calibration requires both measurements to be available.
    No confidence values are invented or estimated.
    """

    def __init__(
        self,
        duration_seconds=5.0,
        min_samples=15,
        head_pitch_std_max=2.5,
        head_yaw_std_max=3.5,
        gaze_pitch_std_max=5.0,
        gaze_yaw_std_max=5.0,
    ):
        self.duration_ms = duration_seconds * 1000
        self.min_samples = min_samples

        self.head_pitch_std_max = head_pitch_std_max
        self.head_yaw_std_max = head_yaw_std_max
        self.gaze_pitch_std_max = gaze_pitch_std_max
        self.gaze_yaw_std_max = gaze_yaw_std_max

        self.observations = deque()
        self.result = None

    def reset(self):
        """Clear collected observations and calibration result."""
        self.observations.clear()
        self.result = None

    def _is_valid(self, observation):
        return (
            observation.face_detected
            and observation.head_pose.available
            and observation.gaze.available
            and observation.head_pose.pitch_deg is not None
            and observation.head_pose.yaw_deg is not None
            and observation.gaze.pitch_deg is not None
            and observation.gaze.yaw_deg is not None
        )

    def _extract_values(self):
        return {
            "head_pitch": [
                o.head_pose.pitch_deg for o in self.observations
            ],
            "head_yaw": [
                o.head_pose.yaw_deg for o in self.observations
            ],
            "gaze_pitch": [
                o.gaze.pitch_deg for o in self.observations
            ],
            "gaze_yaw": [
                o.gaze.yaw_deg for o in self.observations
            ],
        }

    def _check_stability(self, values):
        deviations = {
            key: pstdev(items)
            for key, items in values.items()
        }

        limits = {
            "head_pitch": self.head_pitch_std_max,
            "head_yaw": self.head_yaw_std_max,
            "gaze_pitch": self.gaze_pitch_std_max,
            "gaze_yaw": self.gaze_yaw_std_max,
        }

        stable = all(
            deviations[key] <= limits[key]
            for key in deviations
        )

        return stable, deviations

    def _build_result(self, values, deviations):
        return {
            "calibrated": True,
            "samples": len(self.observations),
            "neutral": {
                "head_pose": {
                    "pitch": mean(values["head_pitch"]),
                    "yaw": mean(values["head_yaw"]),
                },
                "gaze": {
                    "pitch": mean(values["gaze_pitch"]),
                    "yaw": mean(values["gaze_yaw"]),
                },
            },
            "stability": {
                "standard_deviations": deviations,
            },
        }

    def update(self, observation: FrameObservation):
        """
        Add one observation and check whether calibration is ready.

        Returns:
            collecting: More observations are required.
            unstable: Measurements fluctuate too much.
            ready: Stable neutral measurements are available.
            invalid: Required measurements are unavailable.
        """

        if self.result is not None:
            return {
                "status": "ready",
                **self.result,
            }

        if not self._is_valid(observation):
            self.reset()
            return {
                "status": "invalid",
                "reason": (
                    "Face, gaze, and head-pose measurements "
                    "must all be available."
                ),
            }

        self.observations.append(observation)

        # Keep only observations from the calibration time window.
        cutoff = observation.timestamp_ms - self.duration_ms

        while (
            self.observations
            and self.observations[0].timestamp_ms < cutoff
        ):
            self.observations.popleft()

        if len(self.observations) < self.min_samples:
            return {
                "status": "collecting",
                "samples": len(self.observations),
                "required_samples": self.min_samples,
            }

        elapsed_ms = (
            self.observations[-1].timestamp_ms
            - self.observations[0].timestamp_ms
        )

        if elapsed_ms < self.duration_ms:
            return {
                "status": "collecting",
                "samples": len(self.observations),
                "elapsed_ms": elapsed_ms,
            }

        values = self._extract_values()
        stable, deviations = self._check_stability(values)

        if not stable:
            return {
                "status": "unstable",
                "samples": len(self.observations),
                "standard_deviations": deviations,
                "message": (
                    "Please keep your head and eyes steady."
                ),
            }

        self.result = self._build_result(values, deviations)

        return {
            "status": "ready",
            **self.result,
        }

    def get_calibration(self):
        """Return calibration values only after successful calibration."""
        return self.result
