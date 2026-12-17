from types import SimpleNamespace

import pytest

from api import config
from api.services.behavior_tracker import BehaviorTracker


def make_observation(
    head_available=True,
    gaze_available=True,
    face_count=1,
    pitch=0.0,
    yaw=0.0,
):
    return SimpleNamespace(
        face_detected=(face_count > 0),
        quality={"face_count": face_count},
        head_pose=SimpleNamespace(
            available=head_available,
            pitch_deg=pitch if head_available else None,
            yaw_deg=yaw if head_available else None,
            roll_deg=0.0 if head_available else None,
            confidence=None,
        ),
        gaze=SimpleNamespace(
            available=gaze_available,
            pitch_deg=0.0 if gaze_available else None,
            yaw_deg=0.0 if gaze_available else None,
            confidence=None,
        ),
    )


@pytest.fixture
def core_mode(monkeypatch):
    monkeypatch.setattr(config, "ENABLE_GAZEMAP", False)
    monkeypatch.setattr(config, "BASELINE_SECONDS", 2.0)
    monkeypatch.setattr(config, "MIN_BASELINE_SAMPLES", 3)
    monkeypatch.setattr(config, "FACE_MISSING_REVIEW_SECONDS", 5.0)


def calibrated_tracker():
    tracker = BehaviorTracker()

    tracker.update(make_observation(), now=0.0)
    tracker.update(make_observation(), now=1.0)
    result = tracker.update(make_observation(), now=2.0)

    assert tracker.baseline is not None
    assert result["status"] == "NORMAL"

    return tracker


def test_missing_head_pose_is_not_reported_as_normal(core_mode):
    tracker = calibrated_tracker()

    result = tracker.update(
        make_observation(head_available=False),
        now=3.0,
    )

    assert result["status"] == "INSUFFICIENT_DATA"


def test_missing_measurement_resets_deviation_timer(core_mode):
    tracker = calibrated_tracker()

    tracker.update(
        make_observation(pitch=20.0),
        now=3.0,
    )

    assert tracker.deviation_since == 3.0

    result = tracker.update(
        make_observation(head_available=False),
        now=4.0,
    )

    assert result["status"] == "INSUFFICIENT_DATA"
    assert tracker.deviation_since is None


def test_gaze_is_not_required_in_core_mode(core_mode):
    tracker = BehaviorTracker()

    tracker.update(
        make_observation(gaze_available=False),
        now=0.0,
    )
    tracker.update(
        make_observation(gaze_available=False),
        now=1.0,
    )
    result = tracker.update(
        make_observation(gaze_available=False),
        now=2.0,
    )

    assert tracker.baseline is not None
    assert result["status"] == "NORMAL"


def test_response_contains_structured_session_and_quality(core_mode):
    tracker = calibrated_tracker()

    result = tracker.update(make_observation(), now=3.0)

    assert result["session_status"] == "NORMAL"
    assert result["status"] == result["session_status"]
    assert isinstance(result["events"], list)

    quality = result["measurement_quality"]

    assert quality["face_detection_available"] is True
    assert quality["face_count"] == 1
    assert quality["head_pose_available"] is True
    assert quality["head_pose_confidence"] is None
    assert quality["gaze_available"] is False
    assert quality["gaze_confidence"] is None
    assert quality["quality_flags"] == []


def test_response_reports_attention_shift_event(core_mode):
    tracker = calibrated_tracker()

    tracker.update(
        make_observation(yaw=-25.0),
        now=3.0,
    )

    result = tracker.update(
        make_observation(yaw=-25.0),
        now=6.5,
    )

    assert result["session_status"] == "DISTRACTED"

    attention_events = [
        event for event in result["events"]
        if event["type"] == "ATTENTION_SHIFT"
    ]

    assert len(attention_events) == 1
    assert attention_events[0]["direction"] == "LEFT"
    assert attention_events[0]["duration_seconds"] >= 3.0


def test_response_explains_missing_measurements(core_mode):
    tracker = calibrated_tracker()

    result = tracker.update(
        make_observation(head_available=False),
        now=3.0,
    )

    assert result["session_status"] == "INSUFFICIENT_DATA"

    quality = result["measurement_quality"]

    assert quality["head_pose_available"] is False
    assert "HEAD_POSE_UNAVAILABLE" in quality["quality_flags"]
