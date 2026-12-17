
from typing import Optional

from vision.pipeline.observations import FrameObservation
from vision.pipeline.pose_event_detector import PoseEventDetector
from vision.pipeline.gaze_event_detector import GazeEventDetector
from vision.pipeline.calibration_manager import CalibrationManager


class EventOrchestrator:
    """
    Coordinates calibration, head-pose detection and gaze detection.

    Processing sequence:
        1. Collect neutral observations.
        2. Validate calibration stability.
        3. Calibrate both detectors.
        4. Process subsequent observations.
        5. Return unified events.

    Detected events are observations, not cheating decisions.
    """

    def __init__(
        self,
        pose_detector: Optional[PoseEventDetector] = None,
        gaze_detector: Optional[GazeEventDetector] = None,
        calibration_manager: Optional[CalibrationManager] = None,
    ):
        self.pose_detector = (
            pose_detector
            if pose_detector is not None
            else PoseEventDetector()
        )

        self.gaze_detector = (
            gaze_detector
            if gaze_detector is not None
            else GazeEventDetector()
        )

        self.calibration_manager = (
            calibration_manager
            if calibration_manager is not None
            else CalibrationManager()
        )

        self.is_calibrated = False

    def calibrate(self, observation: FrameObservation):
        """Manually calibrate from a validated neutral observation."""

        if not observation.face_detected:
            raise ValueError("Cannot calibrate: no face detected.")

        if not observation.head_pose.available:
            raise ValueError("Cannot calibrate: head-pose unavailable.")

        if not observation.gaze.available:
            raise ValueError("Cannot calibrate: gaze unavailable.")

        self.pose_detector.calibrate_neutral(
            observation.head_pose.pitch_deg,
            observation.head_pose.yaw_deg,
        )

        self.gaze_detector.calibrate_neutral(
            observation.gaze.pitch_deg,
            observation.gaze.yaw_deg,
        )

        self.is_calibrated = True

        return {
            "calibrated": True,
            "head_pose": {
                "neutral_pitch": observation.head_pose.pitch_deg,
                "neutral_yaw": observation.head_pose.yaw_deg,
            },
            "gaze": {
                "neutral_pitch": observation.gaze.pitch_deg,
                "neutral_yaw": observation.gaze.yaw_deg,
            },
        }

    def _calibrate_from_result(self, calibration):
        """Apply averaged neutral measurements to both detectors."""

        neutral = calibration["neutral"]

        head = neutral["head_pose"]
        gaze = neutral["gaze"]

        self.pose_detector.calibrate_neutral(
            pitch=head["pitch"],
            yaw=head["yaw"],
        )

        self.gaze_detector.calibrate_neutral(
            pitch=gaze["pitch"],
            yaw=gaze["yaw"],
        )

        self.is_calibrated = True

    def reset(self):
        """Reset event episodes without losing detector calibration."""

        self.pose_detector.reset()
        self.gaze_detector.reset()

    def process(self, observation: FrameObservation) -> dict:
        """
        Process one frame.

        Before calibration, observations are sent to CalibrationManager.
        After calibration, they are sent to both event detectors.
        """

        timestamp = observation.timestamp_ms / 1000.0

        result = {
            "timestamp_ms": observation.timestamp_ms,
            "face_detected": observation.face_detected,
            "calibrated": self.is_calibrated,
            "events": [],
            "status": "processed",
        }

        # Phase 1: automatic multi-frame calibration.
        if not self.is_calibrated:
            calibration = self.calibration_manager.update(observation)

            result["calibration"] = calibration
            result["status"] = f"calibration_{calibration['status']}"

            if calibration["status"] == "ready":
                self._calibrate_from_result(calibration)
                result["calibrated"] = True
                result["status"] = "calibration_complete"

            return result

        # Phase 2: event detection.
        if not observation.face_detected:
            self.reset()
            result["status"] = "no_face"
            return result

        if observation.head_pose.available:
            head_event = self.pose_detector.update(
                pitch=observation.head_pose.pitch_deg,
                yaw=observation.head_pose.yaw_deg,
                timestamp=timestamp,
            )

            if head_event is not None:
                head_event["source"] = "head_pose_model"
                result["events"].append(head_event)
        else:
            self.pose_detector.reset()

        if observation.gaze.available:
            gaze_event = self.gaze_detector.update(
                pitch=observation.gaze.pitch_deg,
                yaw=observation.gaze.yaw_deg,
                timestamp=timestamp,
            )

            if gaze_event is not None:
                result["events"].append(gaze_event)
        else:
            self.gaze_detector.reset()

        if result["events"]:
            result["status"] = "events_detected"

        return result

    def close(self):
        """Reset temporary state and calibration."""

        self.reset()
        self.calibration_manager.reset()
        self.is_calibrated = False
