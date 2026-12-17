
import numpy as np

from vision.pipeline.head_pose_adapter import HeadPoseAdapter


def main():
    adapter = HeadPoseAdapter()

    try:
        adapter.initialize()

        # Smoke test only: verifies loading, preprocessing and inference.
        # It does not measure prediction accuracy.
        dummy_face = np.zeros(
            (300, 300, 3),
            dtype=np.uint8,
        )

        result = adapter.estimate(dummy_face)

        print("\nPrediction:")
        print(result)

        assert result["available"] is True
        assert isinstance(result["pitch_deg"], float)
        assert isinstance(result["yaw_deg"], float)
        assert isinstance(result["roll_deg"], float)

        print("\nHEAD POSE ADAPTER TEST PASSED")

    finally:
        adapter.close()


if __name__ == "__main__":
    main()
