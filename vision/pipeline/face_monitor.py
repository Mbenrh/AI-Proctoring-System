
import cv2
import csv
import time
import ctypes

from pathlib import Path
from datetime import datetime, timezone


# ============================================================
# CONFIGURATION
# ============================================================

CAMERA_INDEX = 0

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

CAMERA_RETRY_SECONDS = 2

ABSENCE_ALERT_SECONDS = 30 * 60

# Initial OpenCV SFace cosine threshold.
# Calibrate this using consented photos from your own test set.
SIMILARITY_THRESHOLD = 0.363

# Reject uncertain matches when the two best student scores
# are too close.
MIN_IDENTITY_MARGIN = 0.04

WINDOW_NAME = "AI Proctoring - Multi-Student Monitoring"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


# ============================================================
# PATHS
# ============================================================

VISION_DIR = Path(__file__).resolve().parents[1]

DETECTOR_MODEL = (
    VISION_DIR
    / "models"
    / "face_detection_yunet_2023mar.onnx"
)

RECOGNITION_MODEL = (
    VISION_DIR
    / "models"
    / "face_recognition_sface_2021dec.onnx"
)

KNOWN_FACES_DIR = VISION_DIR / "known_faces"

OUTPUT_DIR = VISION_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

CSV_PATH = OUTPUT_DIR / "observations.csv"


# ============================================================
# GENERAL HELPERS
# ============================================================

def timestamp():
    return datetime.now(timezone.utc).isoformat()


def normalize_feature(feature):
    """Normalize an embedding before comparing it."""

    return cv2.normalize(
        feature,
        None,
        alpha=1.0,
        norm_type=cv2.NORM_L2
    )


def show_alert(title, message):
    """Display a Windows notification popup."""

    try:
        ctypes.windll.user32.MessageBoxW(
            0,
            message,
            title,
            0x30
        )
    except Exception:
        print(f"\n{title}: {message}")


def log_event(
    writer,
    file,
    frame_number,
    status,
    student_id="",
    similarity="",
    face_count=0,
    absence_seconds=""
):
    """Write an event to the CSV file."""

    writer.writerow({
        "timestamp": timestamp(),
        "frame_number": frame_number,
        "student_id": student_id,
        "similarity": similarity,
        "face_count": face_count,
        "absence_seconds": absence_seconds,
        "status": status
    })

    file.flush()


# ============================================================
# CAMERA
# ============================================================

def open_camera():
    """Open the webcam."""

    camera = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW
    )

    if not camera.isOpened():
        camera.release()
        return None

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        CAMERA_WIDTH
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        CAMERA_HEIGHT
    )

    return camera


# ============================================================
# MODEL INITIALIZATION
# ============================================================

def initialize_models():

    if not DETECTOR_MODEL.exists():
        raise FileNotFoundError(
            f"YuNet model not found: {DETECTOR_MODEL}"
        )

    if not RECOGNITION_MODEL.exists():
        raise FileNotFoundError(
            f"SFace model not found: {RECOGNITION_MODEL}"
        )

    if not hasattr(cv2, "FaceRecognizerSF"):
        raise RuntimeError(
            "OpenCV FaceRecognizerSF is unavailable. "
            "Check your OpenCV installation."
        )

    detector = cv2.FaceDetectorYN.create(
        str(DETECTOR_MODEL),
        "",
        (320, 320),
        0.80,
        0.30,
        5000
    )

    recognizer = cv2.FaceRecognizerSF.create(
        str(RECOGNITION_MODEL),
        ""
    )

    return detector, recognizer


# ============================================================
# STUDENT ENROLLMENT
# ============================================================

def enroll_students(detector, recognizer):
    """
    Load consented reference photos.

    Folder name = student ID.

    Example:
        known_faces/student_001/photo1.jpg
        known_faces/student_002/photo1.jpg

    Each student's reference embeddings are averaged
    into one in-memory template.
    """

    if not KNOWN_FACES_DIR.exists():
        raise FileNotFoundError(
            f"Enrollment directory not found: {KNOWN_FACES_DIR}"
        )

    students = {}

    student_folders = sorted(
        path for path in KNOWN_FACES_DIR.iterdir()
        if path.is_dir()
    )

    if not student_folders:
        raise RuntimeError(
            "No student folders found in known_faces."
        )

    print("\nLoading enrolled students...")

    for folder in student_folders:

        student_id = folder.name

        embeddings = []

        image_paths = [
            path for path in folder.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ]

        if not image_paths:
            print(
                f"[WARNING] No reference images for {student_id}"
            )
            continue

        for image_path in image_paths:

            image = cv2.imread(str(image_path))

            if image is None:
                print(f"[WARNING] Cannot read {image_path}")
                continue

            height, width = image.shape[:2]

            detector.setInputSize((width, height))

            _, faces = detector.detect(image)

            if faces is None or len(faces) == 0:
                print(
                    f"[WARNING] No face detected in {image_path.name}"
                )
                continue

            # Use the largest detected face in the reference photo.
            largest_face = max(
                faces,
                key=lambda face: face[2] * face[3]
            )

            aligned_face = recognizer.alignCrop(
                image,
                largest_face
            )

            feature = recognizer.feature(aligned_face)

            feature = normalize_feature(feature)

            embeddings.append(feature)

        if not embeddings:
            print(
                f"[WARNING] No usable references for {student_id}"
            )
            continue

        # Average the reference embeddings.
        average_feature = sum(embeddings) / len(embeddings)

        students[student_id] = normalize_feature(
            average_feature
        )

        print(
            f"[ENROLLED] {student_id}: "
            f"{len(embeddings)} reference photo(s)"
        )

    if not students:
        raise RuntimeError(
            "No students could be enrolled. "
            "Check your reference photographs."
        )

    print(f"\nTotal enrolled students: {len(students)}")

    return students


# ============================================================
# FACE RECOGNITION
# ============================================================

def recognize_faces(
    frame,
    faces,
    recognizer,
    students
):
    """
    Compare every detected face against enrolled students.

    Returns:
        {
            detection_index: {
                "student_id": "...",
                "similarity": 0.75
            }
        }

    Uncertain or unmatched faces remain UNKNOWN.
    One enrolled student cannot be assigned to two
    detections in the same frame.
    """

    face_scores = []

    for index, face in enumerate(faces):

        aligned_face = recognizer.alignCrop(
            frame,
            face
        )

        feature = recognizer.feature(aligned_face)

        feature = normalize_feature(feature)

        scores = []

        for student_id, reference_feature in students.items():

            similarity = recognizer.match(
                feature,
                reference_feature,
                cv2.FaceRecognizerSF_FR_COSINE
            )

            scores.append((float(similarity), student_id))

        scores.sort(reverse=True)

        best_score, best_student = scores[0]

        second_score = (
            scores[1][0]
            if len(scores) > 1
            else -1.0
        )

        # Reject weak or ambiguous matches.
        if best_score < SIMILARITY_THRESHOLD:
            face_scores.append({
                "index": index,
                "student_id": None,
                "similarity": best_score
            })

        elif (
            len(scores) > 1
            and best_score - second_score < MIN_IDENTITY_MARGIN
        ):
            face_scores.append({
                "index": index,
                "student_id": None,
                "similarity": best_score
            })

        else:
            face_scores.append({
                "index": index,
                "student_id": best_student,
                "similarity": best_score
            })

    # Resolve duplicate assignments.
    # Keep the strongest detection for each student.
    candidates = [
        item for item in face_scores
        if item["student_id"] is not None
    ]

    candidates.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    assignments = {}
    assigned_students = set()

    for item in candidates:

        student_id = item["student_id"]
        index = item["index"]

        if student_id in assigned_students:
            continue

        assignments[index] = item
        assigned_students.add(student_id)

    # Add unmatched and ambiguous faces as UNKNOWN.
    for item in face_scores:

        index = item["index"]

        if index not in assignments:
            assignments[index] = {
                "student_id": None,
                "similarity": item["similarity"]
            }

    return assignments


# ============================================================
# STUDENT PRESENCE / ABSENCE MANAGEMENT
# ============================================================

def create_student_states(students):

    states = {}

    for student_id in students:

        states[student_id] = {
            "last_seen": None,
            "absence_start": None,
            "alerted": False
        }

    return states


def update_student_presence(
    student_states,
    visible_student_ids,
    now,
    writer,
    file,
    frame_number,
    face_count
):
    """
    Maintain a separate absence timer for every enrolled student.

    The 30-minute alert is displayed when that student returns
    after an absence of at least 30 minutes.
    """

    for student_id, state in student_states.items():

        # -----------------------------------------------
        # Student is visible.
        # -----------------------------------------------

        if student_id in visible_student_ids:

            if state["last_seen"] is None:

                print(f"[PRESENT] {student_id}")

                log_event(
                    writer,
                    file,
                    frame_number,
                    "STUDENT_FIRST_SEEN",
                    student_id,
                    face_count=face_count
                )

            elif state["absence_start"] is not None:

                absence_duration = (
                    now - state["absence_start"]
                )

                minutes = absence_duration / 60

                print(
                    f"[RETURNED] {student_id}: "
                    f"{minutes:.1f} minutes absent"
                )

                if absence_duration >= ABSENCE_ALERT_SECONDS:

                    print(
                        f"[ALERT] {student_id} returned "
                        "after 30 minutes of absence."
                    )

                    log_event(
                        writer,
                        file,
                        frame_number,
                        "RETURNED_AFTER_30_MIN_ABSENCE",
                        student_id,
                        face_count=face_count,
                        absence_seconds=round(
                            absence_duration, 2
                        )
                    )

                    show_alert(
                        "AI Proctoring - Prolonged Absence",
                        (
                            f"Student: {student_id}\n\n"
                            f"Absence duration: {minutes:.1f} minutes.\n\n"
                            "Please review this event."
                        )
                    )

                else:

                    log_event(
                        writer,
                        file,
                        frame_number,
                        "STUDENT_RETURNED",
                        student_id,
                        face_count=face_count,
                        absence_seconds=round(
                            absence_duration, 2
                        )
                    )

                state["absence_start"] = None
                state["alerted"] = False

            state["last_seen"] = now

        # -----------------------------------------------
        # Student is not visible.
        # -----------------------------------------------

        else:

            # Do not count a student as absent before
            # they have ever appeared in the session.
            if state["last_seen"] is None:
                continue

            if state["absence_start"] is None:

                state["absence_start"] = now

                print(
                    f"[ABSENT] {student_id} is no longer visible."
                )

                log_event(
                    writer,
                    file,
                    frame_number,
                    "STUDENT_NOT_VISIBLE",
                    student_id,
                    face_count=face_count
                )


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    # --------------------------------------------------------
    # Initialize models and enrollment
    # --------------------------------------------------------

    print("=" * 60)
    print("AI PROCTORING - MULTI-STUDENT FACE VERIFICATION")
    print("=" * 60)

    detector, recognizer = initialize_models()

    students = enroll_students(
        detector,
        recognizer
    )

    student_states = create_student_states(students)

    # --------------------------------------------------------
    # Initialize camera
    # --------------------------------------------------------

    camera = open_camera()

    if camera is None:
        raise RuntimeError("Cannot access webcam.")

    success, frame = camera.read()

    if not success:
        camera.release()
        raise RuntimeError("Cannot read webcam.")

    height, width = frame.shape[:2]

    detector.setInputSize((width, height))

    # --------------------------------------------------------
    # Runtime variables
    # --------------------------------------------------------

    frame_number = 0
    previous_time = time.perf_counter()

    unknown_active = False

    camera_was_disconnected = False
    camera_lost_at = None

    # --------------------------------------------------------
    # CSV
    # --------------------------------------------------------

    columns = [
        "timestamp",
        "frame_number",
        "student_id",
        "similarity",
        "face_count",
        "absence_seconds",
        "status"
    ]

    print("\nMonitoring started.")
    print("Press Q to stop.")
    print("=" * 60)

    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )

        writer.writeheader()

        try:

            while True:

                # ============================================
                # 1. CAMERA CAPTURE AND RECONNECTION
                # ============================================

                success, frame = camera.read()

                if not success:

                    if not camera_was_disconnected:

                        camera_lost_at = time.monotonic()
                        camera_was_disconnected = True

                        print(
                            "\n[CAMERA] Webcam unavailable. "
                            "Trying to reconnect..."
                        )

                        log_event(
                            writer,
                            file,
                            frame_number,
                            "CAMERA_UNAVAILABLE"
                        )

                    camera.release()
                    camera = None

                    time.sleep(CAMERA_RETRY_SECONDS)

                    camera = open_camera()

                    if camera is None:
                        continue

                    success, frame = camera.read()

                    if not success:
                        camera.release()
                        camera = None
                        continue

                    reconnect_time = time.monotonic()

                    camera_downtime = (
                        reconnect_time - camera_lost_at
                    )

                    # Pause already-running absence timers
                    # while camera access is unavailable.
                    for state in student_states.values():

                        if state["absence_start"] is not None:
                            state["absence_start"] += camera_downtime

                        elif state["last_seen"] is not None:
                            # Start counting a possible absence
                            # only after the camera returns.
                            state["absence_start"] = reconnect_time

                    camera_was_disconnected = False
                    camera_lost_at = None

                    print("[CAMERA] Webcam reconnected.")

                    height, width = frame.shape[:2]

                    detector.setInputSize((width, height))

                    log_event(
                        writer,
                        file,
                        frame_number,
                        "CAMERA_RECONNECTED"
                    )

                # ============================================
                # 2. FACE DETECTION
                # ============================================

                frame_number += 1

                frame_start = time.perf_counter()

                height, width = frame.shape[:2]

                detector.setInputSize((width, height))

                _, faces = detector.detect(frame)

                inference_ms = (
                    time.perf_counter() - frame_start
                ) * 1000

                if faces is None:
                    faces = []

                face_count = len(faces)

                # ============================================
                # 3. FACE RECOGNITION
                # ============================================

                assignments = {}

                if face_count > 0:

                    assignments = recognize_faces(
                        frame,
                        faces,
                        recognizer,
                        students
                    )

                visible_student_ids = set()
                unknown_faces = []

                # ============================================
                # 4. DRAW RECOGNITION RESULTS
                # ============================================

                for index, face in enumerate(faces):

                    x, y, w, h = face[:4].astype(int)

                    confidence = float(face[-1])

                    result = assignments[index]

                    student_id = result["student_id"]
                    similarity = result["similarity"]

                    if student_id is not None:

                        visible_student_ids.add(student_id)

                        label = (
                            f"{student_id} "
                            f"({similarity:.2f})"
                        )

                        color = (0, 255, 0)

                    else:

                        label = (
                            f"UNKNOWN ({similarity:.2f})"
                        )

                        color = (0, 0, 255)

                        unknown_faces.append(index)

                    cv2.rectangle(
                        frame,
                        (x, y),
                        (x + w, y + h),
                        color,
                        2
                    )

                    cv2.putText(
                        frame,
                        label,
                        (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2
                    )

                # ============================================
                # 5. HANDLE UNKNOWN / IDENTITY MISMATCH
                # ============================================

                if unknown_faces:

                    if not unknown_active:

                        print(
                            "\n[IDENTITY MISMATCH] "
                            "An unrecognized or ambiguous face appeared."
                        )

                        log_event(
                            writer,
                            file,
                            frame_number,
                            "UNKNOWN_FACE_DETECTED",
                            face_count=face_count
                        )

                        show_alert(
                            "AI Proctoring - Identity Review",
                            (
                                "An unrecognized or ambiguous face "
                                "has been detected.\n\n"
                                "Please review the situation."
                            )
                        )

                    unknown_active = True

                else:
                    unknown_active = False

                # ============================================
                # 6. UPDATE EACH STUDENT'S ABSENCE TIMER
                # ============================================

                now = time.monotonic()

                update_student_presence(
                    student_states,
                    visible_student_ids,
                    now,
                    writer,
                    file,
                    frame_number,
                    face_count
                )

                # ============================================
                # 7. CALCULATE FPS
                # ============================================

                current_time = time.perf_counter()

                fps = 1 / max(
                    current_time - previous_time,
                    1e-6
                )

                previous_time = current_time

                # ============================================
                # 8. DISPLAY SYSTEM INFORMATION
                # ============================================

                cv2.putText(
                    frame,
                    f"Faces detected: {face_count}",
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

                visible_count = len(visible_student_ids)

                cv2.putText(
                    frame,
                    f"Verified students: {visible_count}",
                    (15, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2
                )

                if unknown_faces:

                    cv2.putText(
                        frame,
                        "IDENTITY REVIEW REQUIRED",
                        (15, frame.shape[0] - 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 0, 255),
                        2
                    )

                cv2.imshow(WINDOW_NAME, frame)

                # ============================================
                # 9. STOP
                # ============================================

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("\nMonitoring stopped.")
                    break

        finally:

            file.flush()

            if camera is not None:
                camera.release()

            cv2.destroyAllWindows()

    print("\nMonitoring finished.")
    print(f"CSV saved to: {CSV_PATH}")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
