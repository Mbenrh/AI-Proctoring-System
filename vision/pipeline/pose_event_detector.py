
from collections import deque


class PoseEventDetector:

    def __init__(
        self,
        pitch_threshold=12.0,
        yaw_threshold=30.0,
        duration_threshold=0.8,
        smoothing_window=3,
        cooldown=2.0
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
        self.last_event_time = 0.0

    def calibrate_neutral(self, pitch, yaw):
        self.neutral_pitch = float(pitch)
        self.neutral_yaw = float(yaw)

        self.reset_episode()
        self.pitch_history.clear()
        self.yaw_history.clear()

        print(
            f"\n[CALIBRATION COMPLETE] "
            f"Pitch: {self.neutral_pitch:.2f} | "
            f"Yaw: {self.neutral_yaw:.2f}"
        )

    def reset_episode(self):
        self.active_event = None
        self.event_start_time = None
        self.event_emitted = False

    def reset(self):
        """Reset temporary state without losing calibration."""
        self.pitch_history.clear()
        self.yaw_history.clear()
        self.reset_episode()

    def classify_pose(self, pitch, yaw):

        if self.neutral_pitch is None:
            return None

        pitch_delta = pitch - self.neutral_pitch
        yaw_delta = yaw - self.neutral_yaw

        # Horizontal movement
        if yaw_delta > self.yaw_threshold:
            return "LOOKING_RIGHT"

        if yaw_delta < -self.yaw_threshold:
            return "LOOKING_LEFT"

        # Vertical movement - corrected for your webcam
        if pitch_delta < -self.pitch_threshold:
            return "LOOKING_DOWN"

        if pitch_delta > self.pitch_threshold:
            return "LOOKING_UP"

        return None


    def update(self, pitch, yaw, timestamp):

        if self.neutral_pitch is None:
            return None

        self.pitch_history.append(float(pitch))
        self.yaw_history.append(float(yaw))

        smooth_pitch = sum(self.pitch_history) / len(
            self.pitch_history
        )

        smooth_yaw = sum(self.yaw_history) / len(
            self.yaw_history
        )

        pitch_delta = smooth_pitch - self.neutral_pitch
        yaw_delta = smooth_yaw - self.neutral_yaw

        detected_event = self.classify_pose(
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

        if timestamp - self.last_event_time < self.cooldown:
            return None

        self.event_emitted = True
        self.last_event_time = timestamp

        return {
            "event": detected_event,
            "duration": duration,
            "pitch": smooth_pitch,
            "yaw": smooth_yaw,
            "pitch_delta": pitch_delta,
            "yaw_delta": yaw_delta
        }
