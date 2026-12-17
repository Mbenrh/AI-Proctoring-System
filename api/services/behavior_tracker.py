
from collections import deque
from statistics import median
from typing import Optional
import time

from api import config


class BehaviorTracker:

    # Duration thresholds
    DISTRACTION_SECONDS = 3.0
    PROLONGED_DEVIATION_SECONDS = 6.0

    # Angular thresholds relative to calibrated baseline
    HEAD_PITCH_LIMIT = 15.0
    HEAD_YAW_LIMIT = 20.0

    GAZE_PITCH_LIMIT = 15.0
    GAZE_YAW_LIMIT = 15.0

    def __init__(self):
        self.samples = []
        self.baseline = None

        self.face_missing_since = None

        self.deviation_since = None
        self.current_direction = None

        self.head_since = None
        self.gaze_since = None

        self.history = deque(maxlen=300)

        self.last_result_status = None

    @staticmethod
    def number(obj, name):
        value = getattr(obj, name, None)

        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def face_count(obs) -> Optional[int]:

        quality = getattr(obs, "quality", None)

        if isinstance(quality, dict):
            for key in (
                "face_count",
                "faces_detected",
                "num_faces",
            ):
                if quality.get(key) is not None:
                    try:
                        return int(quality[key])
                    except (TypeError, ValueError):
                        pass

        value = getattr(obs, "face_count", None)

        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                pass

        detected = getattr(obs, "face_detected", None)

        if detected is True:
            return 1

        if detected is False:
            return 0

        return None

    def reset_deviation(self):
        self.deviation_since = None
        self.current_direction = None
        self.head_since = None
        self.gaze_since = None

    def calculate_direction(self, deltas, head_away, gaze_away):
        """
        Positive pitch: DOWN
        Negative pitch: UP
        Positive yaw: RIGHT
        Negative yaw: LEFT

        The coordinate signs must be validated against webcam tests.
        """

        candidates = []

        if head_away:

            pitch = deltas["head_pitch"]
            yaw = deltas["head_yaw"]

            if pitch is not None:
                candidates.append((
                    abs(pitch) / self.HEAD_PITCH_LIMIT,
                    "DOWN" if pitch > 0 else "UP",
                ))

            if yaw is not None:
                candidates.append((
                    abs(yaw) / self.HEAD_YAW_LIMIT,
                    "RIGHT" if yaw > 0 else "LEFT",
                ))

        if gaze_away:

            pitch = deltas["gaze_pitch"]
            yaw = deltas["gaze_yaw"]

            if pitch is not None:
                candidates.append((
                    abs(pitch) / self.GAZE_PITCH_LIMIT,
                    "DOWN" if pitch > 0 else "UP",
                ))

            if yaw is not None:
                candidates.append((
                    abs(yaw) / self.GAZE_YAW_LIMIT,
                    "RIGHT" if yaw > 0 else "LEFT",
                ))

        if not candidates:
            return "UNKNOWN"

        return max(candidates, key=lambda item: item[0])[1]

    def update(self, obs, now=None):

        now = time.monotonic() if now is None else now

        hp = getattr(obs, "head_pose", None)
        gaze = getattr(obs, "gaze", None)

        head_available = bool(
            getattr(hp, "available", False)
        )

        gaze_available = bool(
            getattr(gaze, "available", False)
        )

        values = {
            "head_pitch": (
                self.number(hp, "pitch_deg")
                if head_available else None
            ),
            "head_yaw": (
                self.number(hp, "yaw_deg")
                if head_available else None
            ),
            "head_roll": (
                self.number(hp, "roll_deg")
                if head_available else None
            ),
            "gaze_pitch": (
                self.number(gaze, "pitch_deg")
                if gaze_available else None
            ),
            "gaze_yaw": (
                self.number(gaze, "yaw_deg")
                if gaze_available else None
            ),
        }

        count = self.face_count(obs)

        evidence = []
        direction = None
        deviation_seconds = 0.0

        # ------------------------------------------
        # FACE DETECTION
        # ------------------------------------------

        if count == 0:

            if self.face_missing_since is None:
                self.face_missing_since = now

            self.reset_deviation()

        elif count == 1:

            self.face_missing_since = None

        elif count is not None and count >= 2:

            evidence.append("Multiple faces detected")
            self.reset_deviation()

        # ------------------------------------------
        # BASELINE CALIBRATION
        # ------------------------------------------

        # Head pose is always required.
        # Gaze is additionally required only in Extended mode.

        required_keys = [
            "head_pitch",
            "head_yaw",
            "head_roll",
        ]

        if config.ENABLE_GAZEMAP:
            required_keys.extend([
                "gaze_pitch",
                "gaze_yaw",
            ])

        valid = (
            count == 1
            and all(
                values[key] is not None
                for key in required_keys
            )
        )

        if self.baseline is None and valid:

            self.samples.append((now, values.copy()))

            self.samples = [
                (timestamp, sample)
                for timestamp, sample in self.samples
                if now - timestamp <= config.BASELINE_SECONDS + 2
            ]

            if (
                now - self.samples[0][0] >= config.BASELINE_SECONDS
                and len(self.samples) >= config.MIN_BASELINE_SAMPLES
            ):

                # Calculate the median independently for each
                # available measurement.
                self.baseline = {
                    key: (
                        median(valid_samples)
                        if valid_samples
                        else None
                    )
                    for key in values
                    for valid_samples in [[
                        sample[key]
                        for _, sample in self.samples
                        if sample[key] is not None
                    ]]
                }

        # ------------------------------------------
        # HEAD + GAZE ANALYSIS
        # ------------------------------------------

        # Missing required measurements interrupt continuous deviation.
        if self.baseline is not None and not valid:
            self.reset_deviation()

        if self.baseline is not None and valid:

            deltas = {
                key: (
                    values[key] - self.baseline[key]
                    if (
                        values[key] is not None
                        and self.baseline.get(key) is not None
                    )
                    else None
                )
                for key in values
            }

            # Head movement thresholds
            head_away = (
                (
                    deltas["head_pitch"] is not None
                    and abs(deltas["head_pitch"])
                    >= self.HEAD_PITCH_LIMIT
                )
                or (
                    deltas["head_yaw"] is not None
                    and abs(deltas["head_yaw"])
                    >= self.HEAD_YAW_LIMIT
                )
            )

            # Eye gaze thresholds
            gaze_away = config.ENABLE_GAZEMAP and (
                (
                    deltas["gaze_pitch"] is not None
                    and abs(deltas["gaze_pitch"])
                    >= self.GAZE_PITCH_LIMIT
                )
                or (
                    deltas["gaze_yaw"] is not None
                    and abs(deltas["gaze_yaw"])
                    >= self.GAZE_YAW_LIMIT
                )
            )

            deviating = head_away or gaze_away

            if deviating:

                direction = self.calculate_direction(
                    deltas,
                    head_away,
                    gaze_away,
                )

                # Start timer on first deviation
                if self.deviation_since is None:

                    self.deviation_since = now
                    self.current_direction = direction

                else:
                    # If direction changes, keep the overall
                    # continuous deviation timer running.
                    self.current_direction = direction

                deviation_seconds = max(
                    0.0,
                    now - self.deviation_since,
                )

                if head_away:
                    self.head_since = (
                        self.head_since or now
                    )

                    evidence.append(
                        "Head direction deviates from baseline"
                    )

                if gaze_away:
                    self.gaze_since = (
                        self.gaze_since or now
                    )

                    evidence.append(
                        "Eye gaze deviates from baseline"
                    )

                evidence.append(
                    f"Looking {direction.lower()}"
                )

                self.history.append({
                    "time": now,
                    "direction": direction,
                    "head_away": head_away,
                    "gaze_away": gaze_away,
                    "duration_seconds": deviation_seconds,
                })

            else:

                # Reset when the student returns to normal
                self.reset_deviation()

            # Expose measured angular deviations
            evidence.append(
                "Head pitch delta: "
                f"{deltas['head_pitch']:.2f}°"
                if deltas["head_pitch"] is not None
                else "Head pitch unavailable"
            )

            evidence.append(
                "Head yaw delta: "
                f"{deltas['head_yaw']:.2f}°"
                if deltas["head_yaw"] is not None
                else "Head yaw unavailable"
            )

            evidence.append(
                "Gaze pitch delta: "
                f"{deltas['gaze_pitch']:.2f}°"
                if deltas["gaze_pitch"] is not None
                else "Gaze pitch unavailable"
            )

            evidence.append(
                "Gaze yaw delta: "
                f"{deltas['gaze_yaw']:.2f}°"
                if deltas["gaze_yaw"] is not None
                else "Gaze yaw unavailable"
            )

        # ------------------------------------------
        # DECISION ENGINE
        # ------------------------------------------

        status = "NORMAL"

        message = (
            "No sustained attention deviation detected."
        )

        if self.baseline is None:

            status = "CALIBRATING"

            message = (
                "Collecting neutral baseline. "
                "Look naturally at the screen."
            )

        elif count is not None and count >= 2:

            status = "REVIEW_REQUIRED"

            message = (
                "Multiple faces detected. "
                "Human review is recommended."
            )

        elif (
            self.face_missing_since is not None
            and now - self.face_missing_since
            >= config.FACE_MISSING_REVIEW_SECONDS
        ):

            status = "REVIEW_REQUIRED"

            message = (
                "Face absent for a sustained period. "
                "Human review is recommended."
            )

        elif not valid:

            status = "INSUFFICIENT_DATA"

            message = (
                "Required face or vision measurements are unavailable. "
                "Attention cannot currently be evaluated."
            )

        elif self.deviation_since is not None:

            deviation_seconds = max(
                0.0,
                now - self.deviation_since,
            )

            if (
                deviation_seconds
                > self.PROLONGED_DEVIATION_SECONDS
            ):

                status = "REVIEW_REQUIRED"

                message = (
                    f"Prolonged {self.current_direction.lower()} "
                    "deviation lasting more than 6 seconds. "
                    "High-priority human review is recommended. "
                    "This does not prove cheating."
                )

            elif (
                deviation_seconds
                > self.DISTRACTION_SECONDS
            ):

                status = "DISTRACTED"

                message = (
                    f"Sustained {self.current_direction.lower()} "
                    "deviation lasting more than 3 seconds."
                )

        self.last_result_status = status

        # ------------------------------------------
        # STRUCTURED RESPONSE
        # ------------------------------------------

        head_measurements_available = all(
            values[key] is not None
            for key in ("head_pitch", "head_yaw", "head_roll")
        )

        gaze_measurements_available = (
            config.ENABLE_GAZEMAP
            and all(
                values[key] is not None
                for key in ("gaze_pitch", "gaze_yaw")
            )
        )

        quality_flags = []

        if count is None:
            quality_flags.append("FACE_DETECTION_UNAVAILABLE")
        elif count == 0:
            quality_flags.append("FACE_NOT_FOUND")
        elif count >= 2:
            quality_flags.append("MULTIPLE_FACES_DETECTED")

        if not head_measurements_available:
            quality_flags.append("HEAD_POSE_UNAVAILABLE")

        if config.ENABLE_GAZEMAP and not gaze_measurements_available:
            quality_flags.append("GAZE_UNAVAILABLE")

        measurement_quality = {
            "face_detection_available": count is not None,
            "face_count": count,
            "head_pose_available": head_measurements_available,
            "head_pose_confidence": (
                self.number(hp, "confidence")
                if head_measurements_available else None
            ),
            "gaze_available": gaze_measurements_available,
            "gaze_confidence": (
                self.number(gaze, "confidence")
                if gaze_measurements_available else None
            ),
            "quality_flags": quality_flags,
        }

        events = []

        if count == 0:
            events.append({
                "type": "FACE_NOT_FOUND",
            })

        elif count is not None and count >= 2:
            events.append({
                "type": "MULTIPLE_FACES",
                "face_count": count,
            })

        if self.deviation_since is not None:
            event_duration = max(0.0, now - self.deviation_since)

            detected_by = []

            if self.head_since is not None:
                detected_by.append("HEAD_POSE")

            if self.gaze_since is not None:
                detected_by.append("GAZE")

            events.append({
                "type": "ATTENTION_SHIFT",
                "direction": self.current_direction,
                "duration_seconds": round(event_duration, 2),
                "detected_by": detected_by,
            })

        self.last_result_status = status

        return {
            # New structured response fields
            "session_status": status,
            "events": events,
            "measurement_quality": measurement_quality,

            # Legacy fields retained for compatibility
            "status": status,
            "message": message,
            "face_count": count,
            "direction": direction or self.current_direction,
            "deviation_duration_seconds": round(
                deviation_seconds, 2
            ),
            "head_pose": {
                "pitch_deg": values["head_pitch"],
                "yaw_deg": values["head_yaw"],
                "roll_deg": values["head_roll"],
            },
            "gaze": {
                "pitch_deg": values["gaze_pitch"],
                "yaw_deg": values["gaze_yaw"],
            },
            "angular_deviation": {
                key: (
                    round(values[key] - self.baseline[key], 2)
                    if (
                        values[key] is not None
                        and self.baseline is not None
                        and self.baseline.get(key) is not None
                    )
                    else None
                )
                for key in values
            },
            "thresholds": {
                "head_pitch_deg": self.HEAD_PITCH_LIMIT,
                "head_yaw_deg": self.HEAD_YAW_LIMIT,
                "gaze_pitch_deg": self.GAZE_PITCH_LIMIT,
                "gaze_yaw_deg": self.GAZE_YAW_LIMIT,
                "distraction_seconds": self.DISTRACTION_SECONDS,
                "review_seconds": self.PROLONGED_DEVIATION_SECONDS,
            },
            "baseline": self.baseline,
            "evidence": evidence,
        }
