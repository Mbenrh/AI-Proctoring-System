
import time
from typing import Optional

import cv2
import numpy as np

from vision.gaze_estimation.gazemap_adapter import GazeMapAdapter
from vision.pipeline.head_pose_adapter import HeadPoseAdapter
from vision.pipeline.observations import FrameObservation


class FrameProcessor:
    """
    Combines YuNet face detection, head-pose estimation,
    optional GazeMap gaze estimation and FrameObservation.

    Version 1 deliberately associates observations only when
    exactly one face is detected in the frame.
    """

    def __init__(
        self,
        detector,
        gazemap_adapter: Optional[GazeMapAdapter] = None,
        head_pose_adapter: Optional[HeadPoseAdapter] = None,
        enable_gazemap: bool = True,
    ):
        self.detector = detector
        self.enable_gazemap = enable_gazemap

        self.gazemap = None
        if self.enable_gazemap:
            self.gazemap = gazemap_adapter or GazeMapAdapter()

        self.head_pose = head_pose_adapter or HeadPoseAdapter()
        self.initialized = False

    def initialize(self):
        if self.initialized:
            return

        if self.enable_gazemap:
            self.gazemap.initialize()

        self.head_pose.initialize()

        self.initialized = True

        print("[FrameProcessor] Initialized successfully.")

    @staticmethod
    def _make_square_crop(frame, face, padding_ratio=0.35):
        """
        Approximate the training square crop using YuNet's
        bounding box. This is not identical to the original
        landmark-based training crop.
        """

        image_height, image_width = frame.shape[:2]

        x, y, width, height = map(float, face[:4])

        center_x = x + width / 2
        center_y = y + height / 2

        side = max(width, height)
        side *= (1 + 2 * padding_ratio)

        half_side = side / 2

        x1 = int(round(center_x - half_side))
        y1 = int(round(center_y - half_side))
        x2 = int(round(center_x + half_side))
        y2 = int(round(center_y + half_side))

        x1_clip = max(0, x1)
        y1_clip = max(0, y1)
        x2_clip = min(image_width, x2)
        y2_clip = min(image_height, y2)

        if x2_clip <= x1_clip or y2_clip <= y1_clip:
            return None

        crop = frame[y1_clip:y2_clip, x1_clip:x2_clip]

        if crop.size == 0:
            return None

        top = max(0, -y1)
        bottom = max(0, y2 - image_height)
        left = max(0, -x1)
        right = max(0, x2 - image_width)

        if top or bottom or left or right:
            crop = cv2.copyMakeBorder(
                crop,
                top,
                bottom,
                left,
                right,
                cv2.BORDER_REFLECT_101,
            )

        return crop

    def process(self, frame, timestamp_ms: Optional[int] = None):
        if not self.initialized:
            raise RuntimeError("Call initialize() before process().")

        if frame is None or not isinstance(frame, np.ndarray):
            raise ValueError("frame must be a valid NumPy image.")

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a three-channel BGR frame.")

        if timestamp_ms is None:
            timestamp_ms = int(time.monotonic() * 1000)

        timestamp_ms = int(timestamp_ms)

        observation = FrameObservation(
            timestamp_ms=timestamp_ms,
            face_detected=False,
        )

        height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))

        _, faces = self.detector.detect(frame)

        if faces is None:
            faces = []

        observation.face_detected = len(faces) > 0

        if len(faces) != 1:
            observation.quality["face_count"] = len(faces)
            observation.quality["association_status"] = (
                "no_face" if len(faces) == 0
                else "ambiguous_multiple_faces"
            )
            return observation

        face = faces[0]

        # Head-pose estimation
        face_crop = self._make_square_crop(frame, face)

        if face_crop is not None:
            try:
                pose = self.head_pose.estimate(face_crop)

                if pose.get("available"):
                    observation.set_head_pose(
                        pitch_deg=pose["pitch_deg"],
                        yaw_deg=pose["yaw_deg"],
                        roll_deg=pose["roll_deg"],
                        confidence=None,
                    )
                else:
                    observation.quality["head_pose_reason"] = (
                        pose.get("reason", "Prediction unavailable")
                    )

            except Exception as exc:
                observation.quality["head_pose_error"] = str(exc)

        else:
            observation.quality["head_pose_reason"] = (
                "Could not construct a valid face crop"
            )

        # Optional GazeMap gaze estimation
        if self.enable_gazemap and self.gazemap is not None:
            try:
                gaze = self.gazemap.estimate(
                    frame,
                    timestamp_ms=timestamp_ms,
                )

                if gaze.get("gaze_available"):
                    combined = gaze["combined_gaze"]

                    observation.gaze.available = True
                    observation.gaze.pitch_deg = combined["pitch_deg"]
                    observation.gaze.yaw_deg = combined["yaw_deg"]
                    observation.gaze.confidence = None

                    observation.quality["gaze_eyes"] = gaze.get(
                        "eyes", {}
                    )

                else:
                    observation.quality["gaze_reason"] = gaze.get(
                        "reason", "Gaze unavailable"
                    )

            except Exception as exc:
                observation.quality["gaze_error"] = str(exc)

        else:
            observation.quality["gaze_reason"] = (
                "Gaze estimation disabled"
            )

        observation.quality["face_count"] = 1
        observation.quality["association_status"] = (
            "single_face_frame"
        )

        return observation

    def close(self):
        if self.gazemap is not None:
            self.gazemap.close()

        self.head_pose.close()
        self.initialized = False
