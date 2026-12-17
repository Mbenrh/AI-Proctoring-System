
import time
from pathlib import Path

import cv2

from vision.pipeline.frame_processor import FrameProcessor


def main():
    vision_dir = Path(__file__).resolve().parents[1]
    output_dir = vision_dir / "outputs" / "head_pose_crops"
    output_dir.mkdir(parents=True, exist_ok=True)

    detector_path = (
        vision_dir / "models" / "face_detection_yunet_2023mar.onnx"
    )

    detector = cv2.FaceDetectorYN.create(
        str(detector_path), "", (320, 320),
        0.80, 0.30, 5000
    )

    processor = FrameProcessor(detector=detector)
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        raise RuntimeError("Cannot access webcam.")

    try:
        processor.initialize()

        print("Look directly at the camera and keep your head still.")
        print("Capturing five crops over approximately 10 seconds.")

        saved = 0
        start = time.monotonic()
        last_capture = start - 2

        while saved < 5:
            success, frame = camera.read()
            if not success:
                continue

            height, width = frame.shape[:2]
            detector.setInputSize((width, height))
            _, faces = detector.detect(frame)

            if faces is not None and len(faces) == 1:
                crop = processor._make_square_crop(frame, faces[0])

                if crop is not None and time.monotonic() - last_capture >= 2:
                    saved += 1
                    path = output_dir / f"neutral_crop_{saved}.jpg"
                    cv2.imwrite(str(path), crop)

                    prediction = processor.head_pose.estimate(crop)

                    print(f"\nCrop {saved}: {prediction}")
                    print(f"Saved: {path}")

                    last_capture = time.monotonic()

            cv2.imshow("Neutral Head-Pose Crop Test", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        print(f"\nSaved {saved} crops in: {output_dir}")

    finally:
        camera.release()
        cv2.destroyAllWindows()
        processor.close()


if __name__ == "__main__":
    main()
