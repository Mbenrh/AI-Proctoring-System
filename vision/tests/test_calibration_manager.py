
from vision.pipeline.calibration_manager import CalibrationManager
from vision.pipeline.observations import (
    FrameObservation,
    GazeObservation,
    HeadPoseObservation,
)


def make_observation(
    timestamp_ms,
    head_pitch=2.0,
    head_yaw=-5.0,
    gaze_pitch=1.0,
    gaze_yaw=3.0,
    face_detected=True,
    head_available=True,
    gaze_available=True,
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


def test_initialization():
    manager = CalibrationManager()

    assert manager.result is None
    assert len(manager.observations) == 0


def test_calibration_requires_minimum_samples_and_duration():
    manager = CalibrationManager(
        duration_seconds=5.0,
        min_samples=15,
    )

    result = None

    for i in range(15):
        result = manager.update(
            make_observation(timestamp_ms=i * 200)
        )

    assert result["status"] == "collecting"

    # Advance to a full five-second observation window.
    result = manager.update(
        make_observation(timestamp_ms=5000)
    )

    assert result["status"] == "ready"
    assert result["calibrated"] is True


def test_stable_calibration_returns_averages():
    manager = CalibrationManager(
        duration_seconds=1.0,
        min_samples=3,
    )

    for timestamp in (0, 500, 1000):
        result = manager.update(
            make_observation(timestamp_ms=timestamp)
        )

    assert result["status"] == "ready"

    neutral = result["neutral"]

    assert neutral["head_pose"]["pitch"] == 2.0
    assert neutral["head_pose"]["yaw"] == -5.0
    assert neutral["gaze"]["pitch"] == 1.0
    assert neutral["gaze"]["yaw"] == 3.0


def test_unstable_calibration_is_rejected():
    manager = CalibrationManager(
        duration_seconds=1.0,
        min_samples=3,
        head_yaw_std_max=1.0,
    )

    manager.update(
        make_observation(timestamp_ms=0, head_yaw=-10.0)
    )

    manager.update(
        make_observation(timestamp_ms=500, head_yaw=0.0)
    )

    result = manager.update(
        make_observation(timestamp_ms=1000, head_yaw=10.0)
    )

    assert result["status"] == "unstable"
    assert result["standard_deviations"]["head_yaw"] > 1.0


def test_missing_face_resets_calibration():
    manager = CalibrationManager(min_samples=3)

    manager.update(make_observation(timestamp_ms=0))
    manager.update(make_observation(timestamp_ms=200))

    result = manager.update(
        make_observation(
            timestamp_ms=400,
            face_detected=False,
        )
    )

    assert result["status"] == "invalid"
    assert len(manager.observations) == 0


def test_missing_gaze_resets_calibration():
    manager = CalibrationManager(min_samples=3)

    manager.update(make_observation(timestamp_ms=0))

    result = manager.update(
        make_observation(
            timestamp_ms=200,
            gaze_available=False,
        )
    )

    assert result["status"] == "invalid"
    assert len(manager.observations) == 0


def test_reset_clears_calibration():
    manager = CalibrationManager(
        duration_seconds=1.0,
        min_samples=3,
    )

    for timestamp in (0, 500, 1000):
        manager.update(make_observation(timestamp_ms=timestamp))

    assert manager.get_calibration() is not None

    manager.reset()

    assert manager.get_calibration() is None
    assert len(manager.observations) == 0
