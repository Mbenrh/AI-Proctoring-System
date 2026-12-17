
import json

from vision.pipeline.observations import FrameObservation


def test_gazemap_conversion():
    gazemap_result = {
        "timestamp_ms": 123456,
        "face_detected": True,
        "gaze_available": True,
        "combined_gaze": {
            "pitch_deg": 2.5,
            "yaw_deg": -8.3,
        },
        "quality": {
            "confidence": None,
            "note": "No calibrated confidence score available.",
        },
    }

    observation = FrameObservation.from_gazemap(
        gazemap_result
    )

    observation.set_head_pose(
        pitch_deg=1.2,
        yaw_deg=4.5,
        roll_deg=0.8,
    )

    output = observation.to_dict()

    print(json.dumps(output, indent=4))

    assert output["face_detected"] is True
    assert output["gaze"]["available"] is True
    assert output["gaze"]["yaw_deg"] == -8.3
    assert output["head_pose"]["available"] is True
    assert output["head_pose"]["pitch_deg"] == 1.2

    print("\nOBSERVATION TEST PASSED")


def test_missing_face():
    observation = FrameObservation.from_gazemap({
        "timestamp_ms": 123457,
        "face_detected": False,
        "gaze_available": False,
        "reason": "No face detected",
    })

    assert observation.face_detected is False
    assert observation.gaze.available is False
    assert observation.head_pose.available is False

    print("MISSING FACE TEST PASSED")


if __name__ == "__main__":
    test_gazemap_conversion()
    test_missing_face()
