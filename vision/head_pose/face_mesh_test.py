
import cv2
import mediapipe as mp


# ============================================================
# 1. INITIALIZE MEDIAPIPE FACE MESH
# ============================================================

# Access MediaPipe's drawing utilities and Face Mesh solution.
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Configure the Face Mesh detector.
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# static_image_mode=False:
# Tracks the face between webcam frames.
#
# max_num_faces=1:
# Detects one face.
#
# refine_landmarks=True:
# Provides more detailed landmarks, especially around the eyes.
#
# The confidence values control detection and tracking thresholds.


# ============================================================
# 2. OPEN WEBCAM
# ============================================================

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    raise RuntimeError("Cannot access webcam.")

print("\n======================================")
print("       MEDIAPIPE FACE MESH TEST")
print("======================================")
print("Look directly at the camera.")
print("Move your head slowly in different directions.")
print("Green lines represent facial landmarks.")
print("Press Q to quit.")
print("======================================\n")


# ============================================================
# 3. PROCESS WEBCAM FRAMES
# ============================================================

try:
    while True:

        # Capture a frame from the webcam.
        success, frame = camera.read()

        if not success:
            print("Cannot read webcam frame.")
            break

        # Flip the image horizontally to create a mirror effect.
        frame = cv2.flip(frame, 1)

        # MediaPipe requires RGB images rather than OpenCV's BGR.
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Detect facial landmarks.
        results = face_mesh.process(rgb_frame)

        # Check whether a face was detected.
        if results.multi_face_landmarks:

            for face_landmarks in results.multi_face_landmarks:

                # Draw the complete facial mesh.
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles
                    .get_default_face_mesh_tesselation_style()
                )

                # Draw facial contours.
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles
                    .get_default_face_mesh_contours_style()
                )

                # Draw the eye iris landmarks.
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_IRISES,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles
                    .get_default_face_mesh_iris_connections_style()
                )

            message = "FACE DETECTED - LANDMARKS TRACKED"
            color = (0, 255, 0)

        else:

            message = "NO FACE DETECTED"
            color = (0, 0, 255)

        # Display detection status.
        cv2.putText(
            frame,
            message,
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2
        )

        cv2.putText(
            frame,
            "Press Q to quit",
            (15, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        # Display the webcam with facial landmarks.
        cv2.imshow(
            "MediaPipe - Facial Landmark Detection",
            frame
        )

        # Press Q to close the application.
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    # Release webcam and close all windows.
    camera.release()
    face_mesh.close()
    cv2.destroyAllWindows()

    print("MediaPipe Face Mesh test finished.")
