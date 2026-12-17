from typing import Any, Dict, List, Optional, Literal

from pydantic import BaseModel, Field


class AnalysisResult(BaseModel):
    session_id: str
    status: str
    message: str
    timestamp_ms: int

    session_status: Optional[str] = None
    events: List[Dict[str, Any]] = Field(default_factory=list)
    measurement_quality: Optional[Dict[str, Any]] = None

    face_count: Optional[int] = None
    head_pose: Optional[Dict[str, Any]] = None
    gaze: Optional[Dict[str, Any]] = None
    baseline: Optional[Dict[str, Any]] = None
    evidence: List[str] = Field(default_factory=list)

    warning: str = (
        "Decision-support output only; "
        "this is not proof of cheating."
    )


class SourceStatusRequest(BaseModel):
    status: Literal[
        "CAMERA_READY",
        "CAMERA_ERROR",
        "FRAME_RECEIVED",
        "STREAM_DISCONNECTED",
    ]

    message: Optional[str] = Field(
        default=None,
        max_length=500,
    )
