
import time
from typing import Optional

import cv2
import numpy as np

from vision.head_pose.head_pose_estimation import estimate_head_pose
from vision.pipeline.head_pose_adapter import HeadPoseAdapter
from vision.pipeline.observations import FrameObservation


class FrameProcessor:
    """
    Combines:
    - YuNet face detection
    - Trained head-pose estimation (preferred)
    - YuNet + solvePnP head-pose fallback
    - Optional GazeMap gaze estimation
    - FrameObservation generation

    Observations are associated only when exactly one face
    is detected in the frame.
    """

    def __init__(
        self,
        detector,
        gazemap_adapter=None,
        head_pose_adapter: Optional[HeadPoseAdapter] = None,
        enable_gazemap: bool = True,
    ):
        self.detector = detector
        self.enable_gazemap = enable_gazemap

        # Initialize optional gaze estimator.
        self.gazemap = None

        if self.enable_gazemap:
            try:
                if gazemap_adapter is not None:
                    self.gazemap = gazemap_adapter
                else:
                    from vision.gaze_estimation.gazemap_adapter import (
                        GazeMapAdapter,
                    )

                    self.gazemap = GazeMapAdapter()

            except (
                ImportError,
                ModuleNotFoundError,
                FileNotFoundError,
            ) as exc:
                self.gazemap = None
                self.enable_gazemap = False

                print(
                    "[FrameProcessor] GazeMap disabled because optional "
                    f"research assets are unavailable: {exc}"
                )

        # Trained head-pose estimator.
        # YuNet solvePnP is used automatically if this is unavailable.
        self.head_pose = head_pose_adapter or HeadPoseAdapter()

        self.initialized = False

    def initialize(self):
        if self.initialized:
            return

        if self.enable_gazemap and self.gazemap is not None:
            self.gazemap.initialize()

        self.head_pose.initialize()

        self.initialized = True

        print("[FrameProcessor] Initialized successfully.")

    @staticmethod
    def _make_square_crop(frame, face, padding_ratio=0.35):
        """
        Construct a padded square face crop using YuNet's
        bounding box.

        This crop is used by the trained head-pose model.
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

    def _estimate_head_pose(self, frame, face, width, height):
        """
        Estimate head pose using the following priority:

        1. Optional trained head-pose model.
        2. YuNet facial landmarks + OpenCV solvePnP.

        Returns:
            (pose_dict, source)

        pose_dict contains:
            pitch_deg
            yaw_deg
            roll_deg
        """

        face_crop = self._make_square_crop(frame, face)

        # ----------------------------------------------------
        # 1. Try the trained head-pose model.
        # ----------------------------------------------------

        if face_crop is not None:
            try:
                model_pose = self.head_pose.estimate(face_crop)

                if model_pose.get("available"):
                    values = [
                        model_pose.get("pitch_deg"),
                        model_pose.get("yaw_deg"),
                        model_pose.get("roll_deg"),
                    ]

                    if all(value is not None for value in values):
                        values = np.asarray(values, dtype=np.float64)

                        if np.isfinite(values).all():
                            return (
                                {
                                    "pitch_deg": float(values[0]),
                                    "yaw_deg": float(values[1]),
                                    "roll_deg": float(values[2]),
                                },
                                "head_pose_model",
                            )

                    print(
                        "[FrameProcessor] Trained model returned "
                        "invalid angles. Trying YuNet fallback."
                    )

                else:
                    print(
                        "[FrameProcessor] Trained head-pose model "
                        "unavailable. Trying YuNet fallback."
                    )

            except Exception as exc:
                print(
                    "[FrameProcessor] Trained head-pose estimation "
                    f"failed: {exc}"
                )

        # ----------------------------------------------------
        # 2. Fallback: YuNet landmarks + solvePnP.
        # ----------------------------------------------------

        try:
            fallback_pose = estimate_head_pose(
                face,
                width,
                height,
            )

            if fallback_pose is not None:
                values = [
                    fallback_pose.get("pitch"),
                    fallback_pose.get("yaw"),
                    fallback_pose.get("roll"),
                ]

                if all(value is not None for value in values):
                    values = np.asarray(values, dtype=np.float64)

                    if np.isfinite(values).all():
                        return (
                            {
                                "pitch_deg": float(values[0]),
                                "yaw_deg": float(values[1]),
                                "roll_deg": float(values[2]),
                            },
                            "yunet_solvepnp",
                        )

        except Exception as exc:
            print(
                "[FrameProcessor] YuNet solvePnP fallback failed: "
                f"{exc}"
            )

        return None, None

    def process(self, frame, timestamp_ms: Optional[int] = None):
        if not self.initialized:
            raise RuntimeError(
                "Call initialize() before process()."
            )

        if frame is None or not isinstance(frame, np.ndarray):
            raise ValueError(
                "frame must be a valid NumPy image."
            )

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                "Expected a three-channel BGR frame."
            )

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

        # ----------------------------------------------------
        # Face association.
        # ----------------------------------------------------

        if len(faces) != 1:
            observation.quality["face_count"] = len(faces)

            observation.quality["association_status"] = (
                "no_face"
                if len(faces) == 0
                else "ambiguous_multiple_faces"
            )

            return observation

        face = faces[0]

        # ----------------------------------------------------
        # Head-pose estimation.
        # ----------------------------------------------------

        pose, pose_source = self._estimate_head_pose(
            frame,
            face,
            width,
            height,
        )

        if pose is not None:
            observation.set_head_pose(
                pitch_deg=pose["pitch_deg"],
                yaw_deg=pose["yaw_deg"],
                roll_deg=pose["roll_deg"],
                confidence=None,
            )

            # Record the actual estimator used.
            observation.head_pose.source = pose_source

            observation.quality["head_pose_source"] = pose_source

        else:
            observation.quality["head_pose_reason"] = (
                "Both trained and YuNet solvePnP estimators "
                "failed or returned invalid measurements."
            )

            observation.quality["head_pose_source"] = None

        # ----------------------------------------------------
        # Optional GazeMap gaze estimation.
        # ----------------------------------------------------

        if self.enable_gazemap and self.gazemap is not None:
            try:
                gaze = self.gazemap.estimate(
                    frame,
                    timestamp_ms=timestamp_ms,
                )

                if gaze.get("gaze_available"):
                    combined = gaze.get("combined_gaze") or {}

                    gaze_pitch = combined.get("pitch_deg")
                    gaze_yaw = combined.get("yaw_deg")

                    if (
                        gaze_pitch is not None
                        and gaze_yaw is not None
                        and np.isfinite(
                            [gaze_pitch, gaze_yaw]
                        ).all()
                    ):
                        observation.gaze.available = True
                        observation.gaze.pitch_deg = float(gaze_pitch)
                        observation.gaze.yaw_deg = float(gaze_yaw)
                        observation.gaze.confidence = None
                        observation.gaze.source = "gazemap"

                        observation.quality["gaze_eyes"] = gaze.get(
                            "eyes", {}
                        )

                    else:
                        observation.quality["gaze_reason"] = (
                            "GazeMap returned invalid gaze angles."
                        )

                else:
                    observation.quality["gaze_reason"] = gaze.get(
                        "reason",
                        "Gaze unavailable",
                    )

            except Exception as exc:
                observation.quality["gaze_error"] = str(exc)

        else:
            observation.quality["gaze_reason"] = (
                "Gaze estimation disabled or unavailable."
            )

        # ----------------------------------------------------
        # Measurement quality metadata.
        # ----------------------------------------------------

        observation.quality["face_count"] = 1

        observation.quality["association_status"] = (
            "single_face_frame"
        )

        observation.quality["head_pose_available"] = (
            observation.head_pose.available
        )

        observation.quality["gaze_available"] = (
            observation.gaze.available
        )

        return observation

    def close(self):
        if self.gazemap is not None:
            self.gazemap.close()

        self.head_pose.close()

        self.initialized = False
