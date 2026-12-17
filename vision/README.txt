AI PROCTORING - EYE GAZE MODULE

Files to copy into your existing vision/ directory:

  gaze_estimation/__init__.py
  gaze_estimation/eye_features.py
  gaze_estimation/calibration.py
  gaze_estimation/gaze_classifier.py
  experiments/test_eye_gaze.py

Compatibility:
- Designed for your existing MediaPipe 0.10.21 legacy FaceMesh setup.
- Uses OpenCV and NumPy already present in your vision/.venv.
- Does not import or modify PyTorch, the head-pose model, or its checkpoint.

Install/check dependencies in PowerShell from vision/:
  .\.venv\Scripts\Activate.ps1
  python -c "import cv2, mediapipe, numpy; print(cv2.__version__, mediapipe.__version__, numpy.__version__)"

Run from vision/:
  python experiments/test_eye_gaze.py

Controls:
- C: start/restart five-point gaze calibration.
- Q: quit.

Calibration procedure:
- Keep your head still and move your eyes only.
- Follow CENTER, UP, DOWN, LEFT, RIGHT prompts.
- Each direction has a short transition and then a 3-second sample period.
- If a direction has too few valid samples, that direction is retried.
- A successful calibration is saved separately as:
  experiments/results/eye_gaze_calibration_v2.json

Important:
- Keep MIRROR_PREVIEW=True if you want the mirrored webcam view. Calibrate and
  run inference with the same setting. The labels are learned from your own
  calibration, so the code does not assume a universal horizontal sign.
- This is a gaze-estimation module, not a validated cheating detector. Validate
  it across lighting, glasses/no-glasses, head movement, and camera placement
  before using it to generate proctoring events.
- The old test_eye_tracking.py and all head_pose files are left unchanged.
