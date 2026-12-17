from pathlib import Path

import cv2
import numpy as np


class HeadPoseAdapter:
    """
    Optional adapter for a separately approved head-pose checkpoint.

    Face detection remains available when PyTorch or the checkpoint is absent.
    This avoids silently claiming head-pose inference without a local model.
    """

    def __init__(self, device="auto", checkpoint_path=None):
        self.vision_dir = Path(__file__).resolve().parents[1]
        self.checkpoint_path = (
            Path(checkpoint_path)
            if checkpoint_path
            else self.vision_dir
            / "experiments"
            / "results"
            / "checkpoints"
            / "best_head_pose_model.pth"
        )
        self.device = None
        self.model = None
        self.torch = None
        self.transform = None
        self.available = False

    def initialize(self):
        if self.available or self.model is not None:
            return

        try:
            import torch
            from torchvision import transforms

            from vision.models.head_pose_model import HeadPoseModel
        except (ImportError, ModuleNotFoundError):
            self.available = False
            print(
                "[HeadPose] Optional trained head-pose model unavailable; "
                "continuing with face detection only."
            )
            return

        self.torch = torch
        if self.device is None:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        if not self.checkpoint_path.exists():
            self.available = False
            print(
                "[HeadPose] Optional checkpoint not found; continuing "
                "without trained head-pose prediction."
            )
            return

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )

        if "model_state_dict" not in checkpoint:
            raise KeyError(
                "Checkpoint does not contain model_state_dict."
            )

        self.model = HeadPoseModel(pretrained=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.available = True

        print(
            f"[HeadPose] Model loaded on {self.device}. "
            f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}"
        )

    def estimate(self, face_crop):
        if not self.available or self.model is None:
            return {
                "available": False,
                "reason": "Optional head-pose model not initialized",
            }

        if face_crop is None or not isinstance(face_crop, np.ndarray):
            raise ValueError("face_crop must be a valid NumPy image.")

        if face_crop.ndim != 3 or face_crop.shape[2] != 3:
            raise ValueError("Expected a three-channel BGR face crop.")

        if face_crop.size == 0:
            raise ValueError("Face crop is empty.")

        face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        image_tensor = self.transform(face_rgb).unsqueeze(0)
        image_tensor = image_tensor.to(self.device)

        with self.torch.inference_mode():
            prediction = self.model(image_tensor)

        values = prediction.squeeze(0).cpu().numpy()

        if values.shape != (3,) or not np.isfinite(values).all():
            return {
                "available": False,
                "reason": "Invalid model prediction",
            }

        pitch, yaw, roll = values.tolist()
        return {
            "available": True,
            "pitch_deg": float(pitch),
            "yaw_deg": float(yaw),
            "roll_deg": float(roll),
        }

    def close(self):
        self.model = None
        self.available = False
        if self.device is not None and getattr(self.device, "type", None) == "cuda":
            if self.torch is not None:
                self.torch.cuda.empty_cache()
