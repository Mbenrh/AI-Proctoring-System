
import time
from pathlib import Path

import cv2

from vision.pipeline.frame_processor import FrameProcessor


def main():
    vision_dir = Path(__file__).resolve().parents[1]

    detector_path = (
        vision_dir / "models" / "face_detection_yunet_2023mar.onnx"
    )

    detector = cv2.FaceDetectorYN.create(
        str(detector_path),
        "",
        (320, 320),
        0.80,
        0.30,
        5000,
    )

    processor = FrameProcessor(detector=detector)

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        raise RuntimeError("Cannot access webcam.")

    try:
        processor.initialize()

        print("\nWebcam integration test started.")
        print("Keep only one face visible for the first test.")
        print("Press Q to stop.")

        frame_number = 0

        while True:
            success, frame = camera.read()

            if not success:
                print("[WARNING] Cannot read webcam frame.")
                break

            frame_number += 1

            timestamp_ms = int(time.monotonic() * 1000)

            observation = processor.process(
                frame,
                timestamp_ms=timestamp_ms,
            )

            if frame_number % 15 == 0:
                print("\nFrame:", frame_number)
                print(observation.to_dict())

            cv2.putText(
                frame,
                f"Faces: {observation.quality.get('face_count', 0)}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

            cv2.imshow("Frame Processor Integration Test", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        processor.close()

        print("\nWebcam integration test stopped.")


if __name__ == "__main__":
    main()
