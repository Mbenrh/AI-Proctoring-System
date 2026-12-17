
import cv2
import numpy as np
from pathlib import Path


# ============================================================
# 1. HEAD POSE ESTIMATION
# ============================================================
# This function estimates the orientation of a detected face.
#
# It returns three angles:
# Pitch = looking up or down
# Yaw   = turning left or right
# Roll  = tilting the head toward a shoulder
#
# IMPORTANT:
# The 3D facial points below are approximate generic points.
# Therefore, the angles are preliminary estimates, not
# calibrated measurements of a real person's head.
# ============================================================

def estimate_head_pose(face, frame_width, frame_height):

    # YuNet detects five facial landmarks:
    # 1. Right eye
    # 2. Left eye
    # 3. Nose
    # 4. Right corner of mouth
    # 5. Left corner of mouth
    #
    # Each landmark has an (x, y) image coordinate.
    image_points = face[4:14].reshape(5, 2).astype(
        np.float64
    )

    # These are approximate 3D coordinates representing
    # the same five facial landmarks.
    #
    # They describe a generic 3D face, not the actual face.
    model_points = np.array([
        (225.0, 170.0, -135.0),   # Right eye
        (-225.0, 170.0, -135.0),  # Left eye
        (0.0, 0.0, 0.0),          # Nose
        (150.0, -150.0, -125.0), # Right mouth
        (-150.0, -150.0, -125.0) # Left mouth
    ], dtype=np.float64)

    # Approximate camera parameters.
    # Focal length is estimated using the image width.
    focal_length = frame_width

    # Camera matrix describes the camera's internal geometry.
    camera_matrix = np.array([
        [focal_length, 0, frame_width / 2],
        [0, focal_length, frame_height / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    # Assume there is no lens distortion.
    distortion = np.zeros((4, 1))

    # solvePnP estimates the rotation and translation
    # needed to align the generic 3D face with the
    # five landmarks detected in the webcam image.
    #
    # EPNP supports pose estimation with five points.
    try:
        success, rotation_vector, translation_vector = (
            cv2.solvePnP(
                model_points,
                image_points,
                camera_matrix,
                distortion,
                flags=cv2.SOLVEPNP_EPNP
            )
        )
    except cv2.error:
        return None

    if not success:
        return None

    # Convert the rotation vector into a 3x3 rotation matrix.
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

    # Extract approximate Euler angles from the rotation matrix.
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_matrix)

    pitch, yaw, roll = angles

    return {
        "pitch": float(pitch),
        "yaw": float(yaw),
        "roll": float(roll)
    }


# ============================================================
# 2. DISPLAY HELPER
# ============================================================
# This function displays readable text on the webcam image.
# A dark background makes the text easier to see.
# ============================================================

def display_text(frame, message, position, color=(255, 255, 255),
                 scale=0.55):

    x, y = position

    cv2.putText(
        frame,
        message,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        4
    )

    cv2.putText(
        frame,
        message,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2
    )


# ============================================================
# 3. MAIN PROGRAM
# ============================================================

def main():

    # Find the vision directory automatically.
    vision_dir = Path(__file__).resolve().parents[1]

    # Load the pretrained YuNet face detection model.
    model_path = (
        vision_dir
        / "models"
        / "face_detection_yunet_2023mar.onnx"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"YuNet model not found: {model_path}"
        )

    # Open the computer webcam.
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        raise RuntimeError(
            "Cannot access webcam. Check camera permissions."
        )

    # Set webcam resolution.
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    success, frame = camera.read()

    if not success:
        camera.release()
        raise RuntimeError("Cannot read webcam image.")

    height, width = frame.shape[:2]

    # Initialize YuNet face detector.
    detector = cv2.FaceDetectorYN.create(
        str(model_path),
        "",
        (width, height),
        0.80,  # Minimum face detection confidence
        0.30,  # NMS threshold
        5000   # Maximum number of detected faces
    )

    # --------------------------------------------------------
    # TERMINAL INSTRUCTIONS
    # --------------------------------------------------------

    print("\n" + "=" * 55)
    print("       AI PROCTORING - HEAD POSE ESTIMATION")
    print("=" * 55)

    print("\nWHAT ARE WE MEASURING?")
    print("Pitch : Head movement UP and DOWN.")
    print("Yaw   : Head movement LEFT and RIGHT.")
    print("Roll  : Head TILT toward the shoulders.")

    print("\nHOW TO TEST THE SYSTEM:")
    print("1. Neutral : Look straight at the camera.")
    print("2. Left    : Turn your head to your left.")
    print("3. Right   : Turn your head to your right.")
    print("4. Up      : Raise your chin.")
    print("5. Down    : Lower your chin.")

    print("\nIMPORTANT:")
    print("- Move your head slowly.")
    print("- Change only one movement at a time.")
    print("- Observe how the corresponding angle changes.")
    print("- These are preliminary, approximate measurements.")

    print("\nPress Q to close the webcam window.")
    print("=" * 55 + "\n")

    # --------------------------------------------------------
    # LIVE WEBCAM LOOP
    # --------------------------------------------------------

    while True:

        # Capture one image from the webcam.
        success, frame = camera.read()

        if not success:
            print("Warning: Cannot read webcam frame.")
            break

        height, width = frame.shape[:2]

        # Update detector input size to match the frame.
        detector.setInputSize((width, height))

        # Detect faces and their five facial landmarks.
        _, faces = detector.detect(frame)

        # Display program title.
        display_text(
            frame,
            "AI PROCTORING - HEAD POSE TEST",
            (15, 25),
            (255, 255, 255),
            0.55
        )

        if faces is not None and len(faces) > 0:

            # Process each detected face.
            for face in faces:

                x, y, w, h = face[:4].astype(int)
                confidence = float(face[-1])

                # Ignore detections below our confidence threshold.
                if confidence < 0.80:
                    continue

                # Estimate the orientation of the face.
                pose = estimate_head_pose(
                    face,
                    width,
                    height
                )

                if pose is None:
                    continue

                pitch = pose["pitch"]
                yaw = pose["yaw"]
                roll = pose["roll"]

                # Draw a green rectangle around the detected face.
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

                # Display the three estimated angles.
                display_text(
                    frame,
                    f"Pitch: {pitch:.1f} deg  (UP / DOWN)",
                    (15, 65),
                    (0, 255, 255)
                )

                display_text(
                    frame,
                    f"Yaw: {yaw:.1f} deg  (LEFT / RIGHT)",
                    (15, 100),
                    (0, 255, 255)
                )

                display_text(
                    frame,
                    f"Roll: {roll:.1f} deg  (HEAD TILT)",
                    (15, 135),
                    (0, 255, 255)
                )

                display_text(
                    frame,
                    f"Detection confidence: {confidence:.2f}",
                    (15, 170),
                    (0, 255, 0)
                )

        else:
            # No face was detected in the current image.
            display_text(
                frame,
                "NO FACE DETECTED - Look at the camera",
                (15, 65),
                (0, 0, 255)
            )

        # Permanent instructions at the bottom of the window.
        display_text(
            frame,
            "TEST: Neutral | Left | Right | Up | Down",
            (15, height - 45),
            (255, 255, 255),
            0.48
        )

        display_text(
            frame,
            "Press Q to quit",
            (15, height - 15),
            (255, 255, 255),
            0.45
        )

        # Show the webcam image with all measurements.
        cv2.imshow(
            "AI Proctoring - Head Pose Estimation",
            frame
        )

        # Press Q to stop the program.
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Release webcam resources and close windows.
    camera.release()
    cv2.destroyAllWindows()

    print("\nHead pose estimation stopped successfully.")


# ============================================================
# 4. PROGRAM ENTRY POINT
# ============================================================
# This ensures main() runs only when this Python file
# is executed directly.
# ============================================================

if __name__ == "__main__":
    main()
