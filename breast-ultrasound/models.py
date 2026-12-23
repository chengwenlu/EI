"""Torchvision's 18-layer 3D ResNet adapted to benign/malignant classification."""

from pathlib import Path

import torch
from torch import nn
from torchvision.models.video import R3D_18_Weights, r3d_18


def build_resnet3d(weights="kinetics400", weights_path=None):
    if weights not in ("kinetics400", "none"):
        raise ValueError("weights must be kinetics400 or none.")
    pretrained = R3D_18_Weights.KINETICS400_V1 if weights == "kinetics400" and weights_path is None else None
    model = r3d_18(weights=pretrained)
    if weights_path is not None:
        state = torch.load(Path(weights_path), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model
