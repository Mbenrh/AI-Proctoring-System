
import cv2
import time
from pathlib import Path


def main():

    # Locate the pretrained YuNet model
    project_dir = Path(__file__).resolve().parents[1]

    model_path = (
        project_dir
        / "models"
        / "face_detection_yunet_2023mar.onnx"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"YuNet model not found: {model_path}"
        )

    # Open webcam
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        raise RuntimeError("Cannot access webcam.")

    # Request a reasonable webcam resolution
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Read initial frame
    success, frame = camera.read()

    if not success:
        camera.release()
        raise RuntimeError("Cannot read webcam frame.")

    height, width = frame.shape[:2]

    # Initialize YuNet face detector
    detector = cv2.FaceDetectorYN.create(
        str(model_path),
        "",
        (width, height),
        0.80,   # Confidence threshold
        0.30,   # Non-maximum suppression threshold
        5000
    )

    print("YuNet face detection started.")
    print("Press Q to quit.")

    previous_time = time.time()

    while True:

        success, frame = camera.read()

        if not success:
            print("Failed to capture frame.")
            break

        height, width = frame.shape[:2]

        # Update detector input size
        detector.setInputSize((width, height))

        # Detect faces
        _, faces = detector.detect(frame)

        detected_count = 0

        if faces is not None:

            for face in faces:

                x, y, w, h = face[:4].astype(int)

                confidence = float(face[-1])

                detected_count += 1

                # Draw face bounding box
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

                # Draw five facial landmarks
                landmarks = face[4:14].reshape(5, 2)

                for point in landmarks:
                    px, py = point.astype(int)

                    cv2.circle(
                        frame,
                        (px, py),
                        3,
                        (0, 0, 255),
                        -1
                    )

                # Display confidence
                label = f"Face: {confidence:.2f}"

                cv2.putText(
                    frame,
                    label,
                    (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        # Calculate FPS
        current_time = time.time()
        fps = 1 / max(current_time - previous_time, 1e-6)
        previous_time = current_time

        # Display statistics
        cv2.putText(
            frame,
            f"Faces: {detected_count}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        cv2.imshow(
            "AI Proctoring - YuNet Face Detection",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
