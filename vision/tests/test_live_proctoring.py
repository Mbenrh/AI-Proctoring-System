
import cv2
import time
from pathlib import Path

from vision.pipeline.frame_processor import FrameProcessor


# ============================================================
# CONFIGURATION
# ============================================================

HEAD_THRESHOLD = 12.0
GAZE_THRESHOLD = 8.0

# Based on the latest observed GazeMap measurements:
# Positive gaze pitch delta = looking down.
# Negative gaze pitch delta = looking up.

SUSTAINED_GAZE_THRESHOLD = 8.0
SUSTAINED_GAZE_RELEASE = 5.0
SUSTAINED_GAZE_DURATION = 2.0

# Allow gaps between slow inference results.
GAZE_MISSING_TIMEOUT = 3.0


# ============================================================
# HEAD MOVEMENT INTERPRETATION
# ============================================================

def interpret_head_movement(pitch, yaw, roll, neutral):

    if neutral is None:
        return "Not calibrated"

    pitch_delta = pitch - neutral["pitch"]
    yaw_delta = yaw - neutral["yaw"]
    roll_delta = roll - neutral["roll"]

    movements = []

    if yaw_delta > HEAD_THRESHOLD:
        movements.append("Head turned right")
    elif yaw_delta < -HEAD_THRESHOLD:
        movements.append("Head turned left")

    if pitch_delta > HEAD_THRESHOLD:
        movements.append("Head looking down")
    elif pitch_delta < -HEAD_THRESHOLD:
        movements.append("Head looking up")

    if roll_delta > HEAD_THRESHOLD:
        movements.append("Head tilted right")
    elif roll_delta < -HEAD_THRESHOLD:
        movements.append("Head tilted left")

    return (
        " + ".join(movements)
        if movements
        else "Head near neutral"
    )


# ============================================================
# EYE GAZE INTERPRETATION
# ============================================================

def interpret_eye_gaze(pitch, yaw, neutral):

    if neutral is None:
        return "Not calibrated"

    pitch_delta = pitch - neutral["pitch"]
    yaw_delta = yaw - neutral["yaw"]

    movements = []

    # Horizontal direction
    if yaw_delta > GAZE_THRESHOLD:
        movements.append("Eyes looking right")
    elif yaw_delta < -GAZE_THRESHOLD:
        movements.append("Eyes looking left")

    # Vertical direction
    # Positive delta = down (observed convention)
    # Negative delta = up (observed convention)

    if pitch_delta >= GAZE_THRESHOLD:
        movements.append("Eyes looking down")
    elif pitch_delta <= -GAZE_THRESHOLD:
        movements.append("Eyes looking up")

    return (
        " + ".join(movements)
        if movements
        else "Eyes near center"
    )


# ============================================================
# SUSTAINED DOWNWARD GAZE DETECTOR
# ============================================================

def detect_sustained_downward_gaze(
    pitch,
    neutral_pitch,
    current_time,
    state
):
    """
    Detect sustained downward eye gaze.

    Start:
        Gaze delta >= +8 degrees.

    Release:
        Gaze delta <= +5 degrees.

    Duration:
        2 seconds.

    Missing predictions:
        Reset only after a sufficiently long gap.
    """

    if pitch is None or neutral_pitch is None:

        if (
            state["last_detected"] is not None
            and current_time - state["last_detected"]
            > GAZE_MISSING_TIMEOUT
        ):

            state["start"] = None
            state["last_detected"] = None

        return False

    pitch_delta = pitch - neutral_pitch

    # Start or continue downward gaze
    if pitch_delta >= SUSTAINED_GAZE_THRESHOLD:

        if state["start"] is None:
            state["start"] = current_time

        state["last_detected"] = current_time

    # Release only when gaze returns sufficiently close
    # to the neutral position.
    elif pitch_delta <= SUSTAINED_GAZE_RELEASE:

        state["start"] = None
        state["last_detected"] = None

    # Between +5 and +8 degrees:
    # retain the previous state to avoid flickering.

    if state["start"] is None:
        return False

    # Check for a long gap between valid predictions.
    if (
        state["last_detected"] is not None
        and current_time - state["last_detected"]
        > GAZE_MISSING_TIMEOUT
    ):

        state["start"] = None
        state["last_detected"] = None

        return False

    duration = current_time - state["start"]

    return duration >= SUSTAINED_GAZE_DURATION


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    processor = None
    camera = None

    neutral_head = None
    neutral_gaze = None

    previous_head = None
    previous_gaze = None
    previous_event = None

    last_debug_time = 0

    downward_gaze_state = {
        "start": None,
        "last_detected": None
    }

    try:

        # ----------------------------------------
        # 1. INITIALIZE YUNET
        # ----------------------------------------

        print("[1/3] Initializing YuNet...")

        vision_dir = Path(__file__).resolve().parents[1]

        yunet_model = (
            vision_dir
            / "models"
            / "face_detection_yunet_2023mar.onnx"
        )

        if not yunet_model.exists():
            raise FileNotFoundError(
                f"YuNet model not found: {yunet_model}"
            )

        detector = cv2.FaceDetectorYN.create(
            str(yunet_model),
            "",
            (320, 320),
            0.80,
            0.30,
            5000
        )

        print("[YuNet] Initialized successfully.")

        # ----------------------------------------
        # 2. INITIALIZE FRAME PROCESSOR
        # ----------------------------------------

        print("[2/3] Initializing FrameProcessor...")

        processor = FrameProcessor(detector)
        processor.initialize()

        # ----------------------------------------
        # 3. OPEN CAMERA
        # ----------------------------------------

        print("[3/3] Opening webcam...")

        camera = cv2.VideoCapture(0)

        if not camera.isOpened():
            raise RuntimeError("Could not open webcam.")

        print("\n========================================")
        print("       AI PROCTORING DETECTOR")
        print("========================================")
        print("C = Calibrate head and eye positions")
        print("R = Reset calibration")
        print("Q = Quit")
        print("----------------------------------------")
        print("Downward gaze threshold: +8 degrees")
        print("Release threshold: +5 degrees")
        print("Sustained duration: 2 seconds")
        print("========================================\n")

        # ========================================
        # WEBCAM LOOP
        # ========================================

        while True:

            success, frame = camera.read()

            if not success:
                print("[Camera] Failed to read frame.")
                break

            current_time = time.monotonic()

            timestamp_ms = int(current_time * 1000)

            observation = processor.process(
                frame,
                timestamp_ms=timestamp_ms
            )

            hp = observation.head_pose
            gaze = observation.gaze

            # ------------------------------------
            # HEAD MOVEMENT
            # ------------------------------------

            if hp.available:

                pitch = hp.pitch_deg
                yaw = hp.yaw_deg
                roll = hp.roll_deg

                head_result = interpret_head_movement(
                    pitch,
                    yaw,
                    roll,
                    neutral_head
                )

            else:

                pitch = None
                yaw = None
                roll = None

                head_result = "Head position unavailable"

            # ------------------------------------
            # EYE GAZE
            # ------------------------------------

            if gaze.available:

                gaze_pitch = gaze.pitch_deg
                gaze_yaw = gaze.yaw_deg

                gaze_result = interpret_eye_gaze(
                    gaze_pitch,
                    gaze_yaw,
                    neutral_gaze
                )

            else:

                gaze_pitch = None
                gaze_yaw = None

                gaze_result = "Eye gaze unavailable"

            # ------------------------------------
            # CALCULATE GAZE DELTAS
            # ------------------------------------

            if (
                gaze_pitch is not None
                and neutral_gaze is not None
            ):

                neutral_gaze_pitch = neutral_gaze["pitch"]

                gaze_delta = (
                    gaze_pitch - neutral_gaze_pitch
                )

            else:

                neutral_gaze_pitch = None
                gaze_delta = None

            if (
                gaze_yaw is not None
                and neutral_gaze is not None
            ):

                gaze_yaw_delta = (
                    gaze_yaw - neutral_gaze["yaw"]
                )

            else:

                gaze_yaw_delta = None

            # ------------------------------------
            # SUSTAINED DOWNWARD GAZE
            # ------------------------------------

            sustained_downward = detect_sustained_downward_gaze(
                gaze_pitch,
                neutral_gaze_pitch,
                current_time,
                downward_gaze_state
            )

            if sustained_downward:

                gaze_event = (
                    "WARNING: SUSTAINED DOWNWARD GAZE"
                )

            elif downward_gaze_state["start"] is not None:

                gaze_event = "Downward gaze being monitored"

            else:

                gaze_event = "No sustained downward gaze"

            if downward_gaze_state["start"] is not None:

                downward_duration = (
                    current_time
                    - downward_gaze_state["start"]
                )

            else:

                downward_duration = 0.0

            # ------------------------------------
            # DISPLAY INFORMATION
            # ------------------------------------

            display_lines = [

                f"HEAD: {head_result}",

                f"EYES: {gaze_result}",

                "",

                (
                    f"Head pitch: {pitch:.2f}"
                    if pitch is not None
                    else "Head pitch: N/A"
                ),

                (
                    f"Head yaw: {yaw:.2f}"
                    if yaw is not None
                    else "Head yaw: N/A"
                ),

                (
                    f"Head roll: {roll:.2f}"
                    if roll is not None
                    else "Head roll: N/A"
                ),

                (
                    f"Gaze pitch: {gaze_pitch:.2f}"
                    if gaze_pitch is not None
                    else "Gaze pitch: N/A"
                ),

                (
                    f"Neutral gaze pitch: {neutral_gaze_pitch:.2f}"
                    if neutral_gaze_pitch is not None
                    else "Neutral gaze pitch: N/A"
                ),

                (
                    f"Gaze delta: {gaze_delta:+.2f}"
                    if gaze_delta is not None
                    else "Gaze delta: N/A"
                ),

                (
                    f"Gaze yaw delta: {gaze_yaw_delta:+.2f}"
                    if gaze_yaw_delta is not None
                    else "Gaze yaw delta: N/A"
                ),

                "",

                gaze_event,

                f"Downward duration: {downward_duration:.1f}s",

                "",

                (
                    "CALIBRATED"
                    if neutral_head is not None
                    and neutral_gaze is not None
                    else "PRESS C TO CALIBRATE"
                )
            ]

            y_position = 25

            for line in display_lines:

                if not line:
                    y_position += 12
                    continue

                if "WARNING" in line:
                    color = (0, 0, 255)

                elif "CALIBRATED" in line:
                    color = (0, 255, 0)

                elif "being monitored" in line:
                    color = (0, 165, 255)

                else:
                    color = (0, 255, 255)

                cv2.putText(
                    frame,
                    line,
                    (15, y_position),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    color,
                    2
                )

                y_position += 25

            # ------------------------------------
            # PRINT DIAGNOSTICS EVERY SECOND
            # ------------------------------------

            if current_time - last_debug_time >= 1.0:

                print("\n========== GAZE DIAGNOSTICS ==========")

                print(f"Gaze pitch: {gaze_pitch}")

                print(f"Neutral pitch: {neutral_gaze_pitch}")

                print(f"Gaze delta: {gaze_delta}")

                print(f"Eye direction: {gaze_result}")

                print(
                    f"Downward duration: {downward_duration:.2f}s"
                )

                print(f"Event: {gaze_event}")

                print("======================================")

                last_debug_time = current_time

            # ------------------------------------
            # PRINT EVENT CHANGES
            # ------------------------------------

            if gaze_event != previous_event:

                print(f"\n[GAZE EVENT] {gaze_event}")

                previous_event = gaze_event

            if (
                head_result != previous_head
                or gaze_result != previous_gaze
            ):

                print("\n------------------------------")

                print(f"HEAD MOVEMENT: {head_result}")

                print(f"EYE GAZE: {gaze_result}")

                print("------------------------------")

                previous_head = head_result
                previous_gaze = gaze_result

            # ------------------------------------
            # DISPLAY WEBCAM
            # ------------------------------------

            cv2.imshow(
                "AI Proctoring - Head and Eye Gaze",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            # ------------------------------------
            # CALIBRATION
            # ------------------------------------

            if key == ord("c"):

                if hp.available and gaze.available:

                    neutral_head = {
                        "pitch": hp.pitch_deg,
                        "yaw": hp.yaw_deg,
                        "roll": hp.roll_deg
                    }

                    neutral_gaze = {
                        "pitch": gaze.pitch_deg,
                        "yaw": gaze.yaw_deg
                    }

                    downward_gaze_state = {
                        "start": None,
                        "last_detected": None
                    }

                    previous_head = None
                    previous_gaze = None
                    previous_event = None

                    print("\n[CALIBRATION COMPLETE]")

                    print("Neutral head:", neutral_head)

                    print("Neutral gaze:", neutral_gaze)

                    print(
                        "\nNow look down and hold that position "
                        "for at least 3 seconds."
                    )

                else:

                    print(
                        "\n[WARNING] Both head pose and eye gaze "
                        "must be available to calibrate."
                    )

            # ------------------------------------
            # RESET
            # ------------------------------------

            elif key == ord("r"):

                neutral_head = None
                neutral_gaze = None

                downward_gaze_state = {
                    "start": None,
                    "last_detected": None
                }

                previous_head = None
                previous_gaze = None
                previous_event = None

                print("\n[CALIBRATION RESET]")

            # ------------------------------------
            # QUIT
            # ------------------------------------

            elif key == ord("q"):
                break

    except KeyboardInterrupt:

        print("\n[INFO] Test interrupted.")

    except Exception as exc:

        print(
            f"\n[ERROR] {type(exc).__name__}: {exc}"
        )

        raise

    finally:

        if camera is not None:
            camera.release()

        cv2.destroyAllWindows()

        if processor is not None:
            processor.close()

        print("\n[INFO] Resources released.")


if __name__ == "__main__":
    main()
