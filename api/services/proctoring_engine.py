
import threading
import time

import cv2
import numpy as np

from api import config
from api.services.behavior_tracker import BehaviorTracker
from vision.pipeline.frame_processor import FrameProcessor


class ProctoringEngine:
    def __init__(self):
        self.processor = None
        self.trackers = {}
        self.lock = threading.Lock()
        self.initialized = False

    def initialize(self):
        """Initialize YuNet, FrameProcessor and the selected vision mode."""

        if self.initialized:
            return

        if not config.YUNET_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"YuNet model not found: {config.YUNET_MODEL_PATH}"
            )

        detector = cv2.FaceDetectorYN.create(
            str(config.YUNET_MODEL_PATH),
            "",
            (320, 320),
            0.80,
            0.30,
            5000,
        )

        self.processor = FrameProcessor(
            detector=detector,
            enable_gazemap=config.ENABLE_GAZEMAP,
        )

        try:
            self.processor.initialize()
        except Exception:
            self.processor.close()
            self.processor = None
            raise

        self.initialized = True

        mode = "Extended (GazeMap)" if config.ENABLE_GAZEMAP else "Core (Head Pose)"
        print(f"[ProctoringEngine] Initialized successfully: {mode}")

    def analyze_bytes(self, image_bytes: bytes, session_id: str):
        """Decode and analyze an image for a given session."""

        if not self.initialized or self.processor is None:
            raise RuntimeError("Engine is not initialized.")

        if not image_bytes:
            raise ValueError("Image data is empty.")

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)

        if frame is None:
            raise ValueError(
                "Invalid image. Send JPEG, PNG, or WEBP bytes."
            )

        height, width = frame.shape[:2]

        try:
            self.processor.detector.setInputSize((width, height))
        except Exception:
            pass

        with self.lock:
            observation = self.processor.process(
                frame,
                timestamp_ms=int(time.monotonic() * 1000),
            )

            tracker = self.trackers.setdefault(
                session_id,
                BehaviorTracker(),
            )

            result = tracker.update(observation)

        result.update({
            "session_id": session_id,
            "timestamp_ms": int(time.time() * 1000),
            "vision_mode": (
                "extended" if config.ENABLE_GAZEMAP else "core"
            ),
            "warning": (
                "Decision-support output only. "
                "These results do not prove cheating."
            ),
        })

        return result

    def reset_session(self, session_id: str):
        """Reset the behavior tracker for one session."""

        with self.lock:
            self.trackers.pop(session_id, None)

    def close(self):
        """Release vision resources and clear engine state."""

        with self.lock:
            if self.processor is not None:
                self.processor.close()
                self.processor = None

            self.trackers.clear()
            self.initialized = False


engine = ProctoringEngine()
