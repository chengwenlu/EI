"""ImageNet frame encoders that return one pooled feature vector per image."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models

from .constants import TIMM_WEIGHTS


TORCHVISION_HEADS = {
    "resnet18": "fc",
    "resnet34": "fc",
    "densenet121": "classifier",
    "efficientnet_b0": "classifier.1",
    "convnext_tiny": "classifier.2",
    "swin_t": "head",
}


def make_frame_encoder(backbone, pretrained, encoder_weights):
    use_pretrained = pretrained and encoder_weights is None
    if backbone in TIMM_WEIGHTS:
        try:
            import timm
        except ModuleNotFoundError as exc:
            if exc.name != "timm":
                raise
            raise RuntimeError(f"{backbone} requires timm==1.0.11. Install it in the active environment.") from exc
        encoder = timm.create_model(TIMM_WEIGHTS[backbone], pretrained=use_pretrained)
    else:
        if backbone not in TORCHVISION_HEADS:
            raise ValueError(f"Unsupported frame encoder: {backbone}.")
        weights = models.get_model_weights(backbone).IMAGENET1K_V1 if use_pretrained else None
        encoder = models.get_model(backbone, weights=weights)

    # Local weights use the original library's full classification state dict.
    if encoder_weights is not None:
        encoder.load_state_dict(torch.load(encoder_weights, map_location="cpu", weights_only=True))
    if backbone in TIMM_WEIGHTS:
        encoder.reset_classifier(0)
        # These encoders project the last spatial stage before removing logits.
        return encoder, encoder.head_hidden_size

    head = TORCHVISION_HEADS[backbone]
    parent_path, _, name = head.rpartition(".")
    feature_dim = encoder.get_submodule(head).in_features
    parent = encoder.get_submodule(parent_path) if parent_path else encoder
    setattr(parent, name, nn.Identity())
    return encoder, feature_dim
