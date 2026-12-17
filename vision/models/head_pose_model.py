
import torch
import torch.nn as nn
from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights,
)


class HeadPoseModel(nn.Module):

    def __init__(self, pretrained=True):
        super().__init__()

        weights = (
            MobileNet_V3_Small_Weights.DEFAULT
            if pretrained
            else None
        )

        self.backbone = mobilenet_v3_small(weights=weights)

        # Replace the original ImageNet classifier
        # with a regression head for Pitch, Yaw, Roll.
        input_features = self.backbone.classifier[-1].in_features

        self.backbone.classifier[-1] = nn.Linear(
            input_features,
            3
        )

    def forward(self, x):
        return self.backbone(x)


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = HeadPoseModel(pretrained=True).to(device)

    dummy_input = torch.randn(32, 3, 224, 224).to(device)

    with torch.no_grad():
        predictions = model(dummy_input)

    print("Device:", device)
    print("Input shape:", dummy_input.shape)
    print("Output shape:", predictions.shape)
    print("Total parameters:", sum(
        p.numel() for p in model.parameters()
    ))
    print("Trainable parameters:", sum(
        p.numel() for p in model.parameters() if p.requires_grad
    ))

    assert predictions.shape == (32, 3)

    print("Model test passed!")
