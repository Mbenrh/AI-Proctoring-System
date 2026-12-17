import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")

def env_path(name, default):
    value = Path(os.getenv(name, default))
    return value if value.is_absolute() else ROOT_DIR / value

YUNET_MODEL_PATH = env_path(
    "YUNET_MODEL_PATH",
    "vision/models/face_detection_yunet_2023mar.onnx",
)
BASELINE_SECONDS = float(os.getenv("BASELINE_SECONDS", "5"))
MIN_BASELINE_SAMPLES = int(os.getenv("MIN_BASELINE_SAMPLES", "5"))
HEAD_YAW_THRESHOLD_DEG = float(os.getenv("HEAD_YAW_THRESHOLD_DEG", "30"))
HEAD_PITCH_THRESHOLD_DEG = float(os.getenv("HEAD_PITCH_THRESHOLD_DEG", "20"))
GAZE_YAW_THRESHOLD_DEG = float(os.getenv("GAZE_YAW_THRESHOLD_DEG", "20"))
GAZE_PITCH_THRESHOLD_DEG = float(os.getenv("GAZE_PITCH_THRESHOLD_DEG", "15"))
DISTRACTION_DURATION_SECONDS = float(os.getenv("DISTRACTION_DURATION_SECONDS", "5"))
FACE_MISSING_REVIEW_SECONDS = float(os.getenv("FACE_MISSING_REVIEW_SECONDS", "5"))
API_TITLE = os.getenv("API_TITLE", "AI Proctoring Engine")
ENABLE_GAZEMAP = os.getenv("ENABLE_GAZEMAP", "false").lower() in {
    "1", "true", "yes", "on"
}