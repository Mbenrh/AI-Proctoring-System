
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class GazeObservation:
    available: bool = False
    pitch_deg: Optional[float] = None
    yaw_deg: Optional[float] = None
    confidence: Optional[float] = None
    source: str = "gazemap"


@dataclass
class HeadPoseObservation:
    available: bool = False
    pitch_deg: Optional[float] = None
    yaw_deg: Optional[float] = None
    roll_deg: Optional[float] = None
    confidence: Optional[float] = None
    source: str = "head_pose_model"


@dataclass
class FrameObservation:
    timestamp_ms: int

    face_detected: bool = False

    gaze: GazeObservation = field(
        default_factory=GazeObservation
    )

    head_pose: HeadPoseObservation = field(
        default_factory=HeadPoseObservation
    )

    quality: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert the observation into a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_gazemap(
        cls,
        result: dict,
        timestamp_ms: Optional[int] = None,
    ):
        """
        Convert a GazeMapAdapter result into a FrameObservation.

        GazeMap does not provide a calibrated confidence score,
        so confidence remains None.
        """

        timestamp = (
            timestamp_ms
            if timestamp_ms is not None
            else result.get("timestamp_ms", 0)
        )

        if not result.get("face_detected", False):
            return cls(
                timestamp_ms=timestamp,
                face_detected=False,
                quality={
                    "gaze_available": False,
                    "reason": result.get(
                        "reason", "No face detected"
                    ),
                },
            )

        gaze_available = result.get(
            "gaze_available", False
        )

        gaze_data = result.get("combined_gaze") or {}

        gaze = GazeObservation(
            available=gaze_available,
            pitch_deg=gaze_data.get("pitch_deg"),
            yaw_deg=gaze_data.get("yaw_deg"),
            confidence=None,
        )

        return cls(
            timestamp_ms=timestamp,
            face_detected=True,
            gaze=gaze,
            quality={
                "gaze_available": gaze_available,
                "gaze_confidence": None,
                "gaze_quality_note": (
                    result.get("quality", {}).get("note")
                ),
            },
        )

    def set_head_pose(
        self,
        pitch_deg: Optional[float],
        yaw_deg: Optional[float],
        roll_deg: Optional[float],
        confidence: Optional[float] = None,
    ):
        """Attach an independently estimated head-pose observation."""

        available = all(
            value is not None
            for value in (pitch_deg, yaw_deg, roll_deg)
        )

        self.head_pose = HeadPoseObservation(
            available=available,
            pitch_deg=pitch_deg,
            yaw_deg=yaw_deg,
            roll_deg=roll_deg,
            confidence=confidence,
        )
