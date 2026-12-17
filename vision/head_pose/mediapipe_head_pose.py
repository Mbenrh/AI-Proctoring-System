
import cv2
import mediapipe as mp
import numpy as np


# ============================================================
# 1. MEDIAPIPE CONFIGURATION
# ============================================================

mp_face_mesh = mp.solutions.face_mesh

# Select six facial landmarks.
# MediaPipe provides 468 or 478 landmarks depending on settings.
LANDMARK_IDS = {
    "nose": 1,
    "chin": 152,
    "left_eye": 33,
    "right_eye": 263,
    "left_mouth": 61,
    "right_mouth": 291
}


# ============================================================
# 2. GENERIC 3D FACE MODEL
# ============================================================

# Approximate 3D coordinates corresponding to the six
# facial landmarks selected above.
#
# These are generic reference coordinates, not actual
# measurements of the user's face.
#
# Coordinate convention:
# X = horizontal
# Y = vertical
# Z = depth

MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),          # Nose
    (0.0, 330.0, -65.0),      # Chin
    (-225.0, -170.0, -135.0), # Left eye
    (225.0, -170.0, -135.0),  # Right eye
    (-150.0, 150.0, -125.0),  # Left mouth
    (150.0, 150.0, -125.0)    # Right mouth
], dtype=np.float64)


# ============================================================
# 3. ESTIMATE HEAD POSE
# ============================================================

def estimate_head_pose(landmarks, frame_width, frame_height):

    image_points = []

    # Convert normalized MediaPipe coordinates into pixels.
    for landmark_id in LANDMARK_IDS.values():

        landmark = landmarks.landmark[landmark_id]

        x = landmark.x * frame_width
        y = landmark.y * frame_height

        image_points.append((x, y))

    image_points = np.array(
        image_points,
        dtype=np.float64
    )

    # Approximate camera intrinsic matrix.
    focal_length = frame_width

    camera_matrix = np.array([
        [focal_length, 0, frame_width / 2],
        [0, focal_length, frame_height / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    distortion = np.zeros((4, 1))

    # Estimate rotation and translation.
    try:

        success, rotation_vector, translation_vector = (
            cv2.solvePnP(
                MODEL_POINTS,
                image_points,
                camera_matrix,
                distortion,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
        )

    except cv2.error:
        return None

    if not success:
        return None

    # Convert rotation vector into a rotation matrix.
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

    # Extract approximate Euler angles.
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(
        rotation_matrix
    )

    pitch, yaw, roll = angles

    return {
        "pitch": float(pitch),
        "yaw": float(yaw),
        "roll": float(roll)
    }


# ============================================================
# 4. MAIN WEBCAM PROGRAM
# ============================================================

def main():

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        raise RuntimeError("Cannot access webcam.")

    print("\n====================================")
    print("   MEDIAPIPE HEAD POSE ESTIMATION")
    print("====================================")
    print("Pitch = Looking up / down")
    print("Yaw   = Turning left / right")
    print("Roll  = Tilting your head")
    print("\nKeep your face visible.")
    print("Move your head slowly.")
    print("Press Q to quit.")
    print("====================================\n")

    # Create Face Mesh detector.
    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        while True:

            success, frame = camera.read()

            if not success:
                print("Cannot read webcam.")
                break

            # Mirror the webcam image.
            frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]

            # MediaPipe requires RGB images.
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            results = face_mesh.process(rgb_frame)

            if results.multi_face_landmarks:

                for landmarks in results.multi_face_landmarks:

                    # Draw facial landmarks.
                    mp.solutions.drawing_utils.draw_landmarks(
                        frame,
                        landmarks,
                        mp_face_mesh.FACEMESH_CONTOURS
                    )

                    # Estimate head pose.
                    pose = estimate_head_pose(
                        landmarks,
                        width,
                        height
                    )

                    if pose is not None:

                        pitch = pose["pitch"]
                        yaw = pose["yaw"]
                        roll = pose["roll"]

                        # Display estimated angles.
                        cv2.putText(
                            frame,
                            f"Pitch: {pitch:.1f} deg",
                            (15, 35),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (0, 255, 255),
                            2
                        )

                        cv2.putText(
                            frame,
                            f"Yaw: {yaw:.1f} deg",
                            (15, 70),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (0, 255, 255),
                            2
                        )

                        cv2.putText(
                            frame,
                            f"Roll: {roll:.1f} deg",
                            (15, 105),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (0, 255, 255),
                            2
                        )

            else:

                cv2.putText(
                    frame,
                    "NO FACE DETECTED",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            cv2.putText(
                frame,
                "Press Q to quit",
                (15, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.imshow(
                "MediaPipe Head Pose Estimation",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
