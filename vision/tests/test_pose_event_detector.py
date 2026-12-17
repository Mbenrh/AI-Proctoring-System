
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.pose_event_detector import PoseEventDetector


def test_detect_looking_right():
    detector = PoseEventDetector(
        duration_threshold=2.0,
        smoothing_window=1,
    )
    detector.calibrate_neutral(pitch=0, yaw=0)

    assert detector.update(0, 40, 0.0) is None
    assert detector.update(0, 40, 1.0) is None

    event = detector.update(0, 40, 2.1)

    assert event is not None
    assert event["event"] == "LOOKING_RIGHT"


def test_detect_looking_left():
    detector = PoseEventDetector(
        duration_threshold=2.0,
        smoothing_window=1,
    )
    detector.calibrate_neutral(pitch=0, yaw=0)

    detector.update(0, -40, 0.0)
    detector.update(0, -40, 1.0)

    event = detector.update(0, -40, 2.1)

    assert event is not None
    assert event["event"] == "LOOKING_LEFT"


def test_detect_looking_down():
    detector = PoseEventDetector(
        duration_threshold=2.0,
        smoothing_window=1,
    )
    detector.calibrate_neutral(pitch=0, yaw=0)

    detector.update(-35, 0, 0.0)
    detector.update(-35, 0, 1.0)

    event = detector.update(-35, 0, 2.1)

    assert event is not None
    assert event["event"] == "LOOKING_DOWN"


def test_no_event_for_short_duration():
    detector = PoseEventDetector(
        duration_threshold=2.0,
        smoothing_window=1,
    )
    detector.calibrate_neutral(pitch=0, yaw=0)

    detector.update(0, 40, 0.0)

    event = detector.update(0, 40, 1.0)

    assert event is None


def test_no_event_for_normal_pose():
    detector = PoseEventDetector(smoothing_window=1)
    detector.calibrate_neutral(pitch=0, yaw=0)

    event = detector.update(0, 5, 0.0)

    assert event is None


def test_event_emitted_only_once_during_same_episode():
    detector = PoseEventDetector(
        duration_threshold=2.0,
        smoothing_window=1,
    )
    detector.calibrate_neutral(pitch=0, yaw=0)

    detector.update(0, 40, 0.0)
    detector.update(0, 40, 1.0)

    first_event = detector.update(0, 40, 2.1)
    second_event = detector.update(0, 40, 5.0)
    third_event = detector.update(0, 40, 10.0)

    assert first_event is not None
    assert second_event is None
    assert third_event is None


def test_event_can_be_detected_again_after_reset():
    detector = PoseEventDetector(
        duration_threshold=2.0,
        smoothing_window=1,
    )
    detector.calibrate_neutral(pitch=0, yaw=0)

    detector.update(0, 40, 0.0)
    detector.update(0, 40, 1.0)

    first_event = detector.update(0, 40, 2.1)

    # Return to neutral to reset the current event episode.
    detector.update(0, 0, 3.0)

    detector.update(0, 40, 4.0)
    detector.update(0, 40, 5.0)

    second_event = detector.update(0, 40, 6.1)

    assert first_event is not None
    assert second_event is not None
    assert second_event["event"] == "LOOKING_RIGHT"


def test_detect_looking_up():
    detector = PoseEventDetector(
        duration_threshold=0.8,
        smoothing_window=1,
        cooldown=0.0,
    )
    detector.calibrate_neutral(pitch=0, yaw=0)

    detector.update(35, 0, 0.0)
    event = detector.update(35, 0, 0.9)

    assert event is not None
    assert event["event"] == "LOOKING_UP"


def test_detect_looking_down_with_new_threshold():
    detector = PoseEventDetector(
        duration_threshold=0.8,
        smoothing_window=1,
        cooldown=0.0,
    )
    detector.calibrate_neutral(pitch=0, yaw=0)

    detector.update(-35, 0, 0.0)
    event = detector.update(-35, 0, 0.9)

    assert event is not None
    assert event["event"] == "LOOKING_DOWN"
