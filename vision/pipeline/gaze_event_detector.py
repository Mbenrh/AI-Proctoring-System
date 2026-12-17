
from collections import deque


class GazeEventDetector:
    """
    Detects sustained gaze deviations relative to a calibrated
    neutral gaze position.

    This reports observations, not cheating decisions.
    """

    def __init__(
        self,
        pitch_threshold=15.0,
        yaw_threshold=20.0,
        duration_threshold=0.8,
        smoothing_window=3,
        cooldown=2.0,
    ):
        self.pitch_threshold = pitch_threshold
        self.yaw_threshold = yaw_threshold
        self.duration_threshold = duration_threshold
        self.cooldown = cooldown

        self.pitch_history = deque(maxlen=smoothing_window)
        self.yaw_history = deque(maxlen=smoothing_window)

        self.neutral_pitch = None
        self.neutral_yaw = None

        self.active_event = None
        self.event_start_time = None
        self.event_emitted = False
        self.last_event_time = None

    def calibrate_neutral(self, pitch, yaw):
        self.neutral_pitch = float(pitch)
        self.neutral_yaw = float(yaw)
        self.reset()

    def reset_episode(self):
        self.active_event = None
        self.event_start_time = None
        self.event_emitted = False

    def reset(self):
        """Clear temporary state without losing calibration."""
        self.pitch_history.clear()
        self.yaw_history.clear()
        self.reset_episode()

    def classify_gaze(self, pitch, yaw):
        if self.neutral_pitch is None:
            return None

        pitch_delta = pitch - self.neutral_pitch
        yaw_delta = yaw - self.neutral_yaw

        if yaw_delta > self.yaw_threshold:
            return "GAZE_DEVIATION_RIGHT"

        if yaw_delta < -self.yaw_threshold:
            return "GAZE_DEVIATION_LEFT"

        if pitch_delta > self.pitch_threshold:
            return "GAZE_DEVIATION_UP"

        if pitch_delta < -self.pitch_threshold:
            return "GAZE_DEVIATION_DOWN"

        return None

    def update(self, pitch, yaw, timestamp):
        if self.neutral_pitch is None:
            return None

        if pitch is None or yaw is None:
            self.reset_episode()
            self.pitch_history.clear()
            self.yaw_history.clear()
            return None

        self.pitch_history.append(float(pitch))
        self.yaw_history.append(float(yaw))

        smooth_pitch = sum(self.pitch_history) / len(self.pitch_history)
        smooth_yaw = sum(self.yaw_history) / len(self.yaw_history)

        pitch_delta = smooth_pitch - self.neutral_pitch
        yaw_delta = smooth_yaw - self.neutral_yaw

        detected_event = self.classify_gaze(
            smooth_pitch,
            smooth_yaw
        )

        if detected_event is None:
            self.reset_episode()
            return None

        if detected_event != self.active_event:
            self.active_event = detected_event
            self.event_start_time = timestamp
            self.event_emitted = False

        if self.event_emitted:
            return None

        duration = timestamp - self.event_start_time

        if duration < self.duration_threshold:
            return None

        if (
            self.last_event_time is not None
            and timestamp - self.last_event_time < self.cooldown
        ):
            return None

        self.event_emitted = True
        self.last_event_time = timestamp

        return {
            "event": detected_event,
            "duration": duration,
            "gaze_pitch": smooth_pitch,
            "gaze_yaw": smooth_yaw,
            "pitch_delta": pitch_delta,
            "yaw_delta": yaw_delta,
            "source": "gazemap",
        }
