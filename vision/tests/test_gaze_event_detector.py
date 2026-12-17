
from vision.pipeline.gaze_event_detector import GazeEventDetector


def test_calibration():
    detector = GazeEventDetector()
    detector.calibrate_neutral(0.0, 0.0)

    assert detector.neutral_pitch == 0.0
    assert detector.neutral_yaw == 0.0


def test_sustained_gaze_deviation():
    detector = GazeEventDetector(
        pitch_threshold=15.0,
        yaw_threshold=20.0,
        duration_threshold=0.8,
        smoothing_window=1,
        cooldown=2.0,
    )

    detector.calibrate_neutral(0.0, 0.0)

    assert detector.update(0.0, 25.0, 0.0) is None
    assert detector.update(0.0, 25.0, 0.4) is None

    event = detector.update(0.0, 25.0, 0.9)

    assert event is not None
    assert event["event"] == "GAZE_DEVIATION_RIGHT"
    assert event["duration"] >= 0.8
    assert event["source"] == "gazemap"


def test_short_deviation_is_ignored():
    detector = GazeEventDetector(smoothing_window=1)
    detector.calibrate_neutral(0.0, 0.0)

    assert detector.update(0.0, 25.0, 0.0) is None
    assert detector.update(0.0, 0.0, 0.3) is None


def test_missing_observation_resets_episode():
    detector = GazeEventDetector(smoothing_window=1)
    detector.calibrate_neutral(0.0, 0.0)

    detector.update(0.0, 25.0, 0.0)
    detector.update(0.0, 25.0, 0.4)

    assert detector.update(None, None, 0.5) is None
    assert detector.active_event is None
    assert detector.event_start_time is None
