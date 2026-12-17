
import pytest

from vision.pipeline.event_orchestrator import EventOrchestrator
from vision.pipeline.observations import (
    FrameObservation,
    GazeObservation,
    HeadPoseObservation,
)


def make_observation(
    timestamp_ms=1000,
    face_detected=True,
    head_available=True,
    gaze_available=True,
    head_pitch=0.0,
    head_yaw=0.0,
    gaze_pitch=0.0,
    gaze_yaw=0.0,
):
    return FrameObservation(
        timestamp_ms=timestamp_ms,
        face_detected=face_detected,
        head_pose=HeadPoseObservation(
            available=head_available,
            pitch_deg=head_pitch if head_available else None,
            yaw_deg=head_yaw if head_available else None,
            roll_deg=0.0 if head_available else None,
        ),
        gaze=GazeObservation(
            available=gaze_available,
            pitch_deg=gaze_pitch if gaze_available else None,
            yaw_deg=gaze_yaw if gaze_available else None,
        ),
    )


def test_orchestrator_initialization():
    orchestrator = EventOrchestrator()

    assert orchestrator.is_calibrated is False
    assert orchestrator.pose_detector is not None
    assert orchestrator.gaze_detector is not None


def test_processing_before_calibration():
    orchestrator = EventOrchestrator()

    observation = make_observation(
        timestamp_ms=1000
    )

    result = orchestrator.process(observation)

    assert result["status"] == "calibration_collecting"
    assert result["calibrated"] is False
    assert result["events"] == []

    assert result["calibration"]["status"] == "collecting"


def test_successful_calibration():
    orchestrator = EventOrchestrator()

    observation = make_observation(
        head_pitch=2.0,
        head_yaw=-5.0,
        gaze_pitch=1.0,
        gaze_yaw=3.0,
    )

    result = orchestrator.calibrate(observation)

    assert orchestrator.is_calibrated is True
    assert result["calibrated"] is True
    assert result["head_pose"]["neutral_pitch"] == 2.0
    assert result["gaze"]["neutral_yaw"] == 3.0


def test_calibration_rejects_missing_face():
    orchestrator = EventOrchestrator()

    observation = make_observation(face_detected=False)

    with pytest.raises(ValueError):
        orchestrator.calibrate(observation)


def test_calibration_rejects_unavailable_gaze():
    orchestrator = EventOrchestrator()

    observation = make_observation(gaze_available=False)

    with pytest.raises(ValueError):
        orchestrator.calibrate(observation)


def test_no_face_resets_detector_episodes():
    orchestrator = EventOrchestrator()

    neutral = make_observation()
    orchestrator.calibrate(neutral)

    missing_face = make_observation(
        timestamp_ms=2000,
        face_detected=False,
    )

    result = orchestrator.process(missing_face)

    assert result["status"] == "no_face"
    assert result["events"] == []
    assert orchestrator.pose_detector.active_event is None
    assert orchestrator.gaze_detector.active_event is None


def test_missing_gaze_does_not_block_head_pose():
    orchestrator = EventOrchestrator()
    orchestrator.calibrate(make_observation())

    observation = make_observation(
        timestamp_ms=2000,
        gaze_available=False,
        head_available=True,
    )

    result = orchestrator.process(observation)

    assert result["status"] == "processed"
    assert result["events"] == []


def test_missing_head_pose_does_not_block_gaze():
    orchestrator = EventOrchestrator()
    orchestrator.calibrate(make_observation())

    observation = make_observation(
        timestamp_ms=2000,
        head_available=False,
        gaze_available=True,
    )

    result = orchestrator.process(observation)

    assert result["status"] == "processed"
    assert result["events"] == []
