
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from vision.models.head_pose_model import HeadPoseModel


class HeadPoseAdapter:
    """
    Inference adapter for the trained MobileNetV3 head-pose model.

    Input: BGR face crop.
    Output: pitch, yaw and roll in degrees.

    Face detection and cropping are handled by the caller.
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

        if device == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)

        self.model = None

        # Same resize and ImageNet normalization as training.
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def initialize(self):
        if self.model is not None:
            return

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Head-pose checkpoint not found: "
                f"{self.checkpoint_path}"
            )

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

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.to(self.device)
        self.model.eval()

        print(
            f"[HeadPose] Model loaded on {self.device}. "
            f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}"
        )

        if "validation_mae" in checkpoint:
            print(
                "[HeadPose] Validation MAE: "
                f"{checkpoint['validation_mae']:.3f} degrees"
            )

    @torch.inference_mode()
    def estimate(self, face_crop):
        if self.model is None:
            raise RuntimeError(
                "Call initialize() before estimate()."
            )

        if face_crop is None or not isinstance(face_crop, np.ndarray):
            raise ValueError("face_crop must be a valid NumPy image.")

        if face_crop.ndim != 3 or face_crop.shape[2] != 3:
            raise ValueError("Expected a three-channel BGR face crop.")

        if face_crop.size == 0:
            raise ValueError("Face crop is empty.")

        face_rgb = cv2.cvtColor(
            face_crop,
            cv2.COLOR_BGR2RGB,
        )

        image_tensor = self.transform(face_rgb).unsqueeze(0)
        image_tensor = image_tensor.to(self.device)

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

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
