
import numpy as np

from vision.pipeline.head_pose_adapter import HeadPoseAdapter
from vision.pipeline.observations import FrameObservation


def main():
    adapter = HeadPoseAdapter()

    try:
        adapter.initialize()

        # Smoke-test image only; not an accuracy test.
        dummy_face = np.zeros((300, 300, 3), dtype=np.uint8)

        prediction = adapter.estimate(dummy_face)

        observation = FrameObservation(
            timestamp_ms=1000,
            face_detected=True,
        )

        if prediction["available"]:
            observation.set_head_pose(
                pitch_deg=prediction["pitch_deg"],
                yaw_deg=prediction["yaw_deg"],
                roll_deg=prediction["roll_deg"],
                confidence=None,
            )

        result = observation.to_dict()

        print("\nFrame observation:")
        print(result)

        assert result["face_detected"] is True
        assert result["head_pose"]["available"] is True
        assert result["head_pose"]["confidence"] is None

        print("\nHEAD POSE OBSERVATION INTEGRATION PASSED")

    finally:
        adapter.close()


if __name__ == "__main__":
    main()
