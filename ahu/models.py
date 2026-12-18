"""ResNet-18 encoders with masked mean or frame attention aggregation."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class MaskedPooling(nn.Module):
    def __init__(self, feature_dim: int, mode: str = "mean", hidden: int = 128):
        super().__init__()
        if mode not in {"mean", "attention"}:
            raise ValueError("Pooling mode must be mean or attention.")
        self.mode = mode
        self.scorer = nn.Sequential(nn.Linear(feature_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1)) if mode == "attention" else None

    def forward(self, features: torch.Tensor, mask: torch.Tensor):
        if features.ndim != 3 or mask.shape != features.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("Expected features [B,T,D] and a Boolean mask [B,T].")
        if not mask.any(dim=1).all():
            raise ValueError("Every sample must contain at least one valid frame.")
        if self.scorer is None:
            weights = mask.to(features.dtype) / mask.sum(dim=1, keepdim=True)
        else:
            scores = self.scorer(features).squeeze(-1)
            weights = torch.softmax(scores.masked_fill(~mask, -torch.inf), dim=1)
        pooled = (features.masked_fill(~mask.unsqueeze(-1), 0) * weights.unsqueeze(-1)).sum(dim=1)
        return pooled, weights


class FrameClassifier(nn.Module):
    def __init__(self, num_classes: int = 13, pooling: str = "mean", pretrained: bool = True, attention_hidden: int = 128, encoder_weights: str | Path | None = None, encoder: nn.Module | None = None, feature_dim: int = 512):
        super().__init__()
        if encoder is None:
            weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained and encoder_weights is None else None
            encoder = resnet18(weights=weights)
            if encoder_weights is not None:
                state = torch.load(encoder_weights, map_location="cpu", weights_only=True)
                encoder.load_state_dict(state)
            encoder.fc = nn.Identity()
        self.encoder = encoder
        self.feature_dim = feature_dim
        self.pooling = MaskedPooling(feature_dim, pooling, attention_hidden)
        self.head = nn.Linear(feature_dim, num_classes)

    def encode(self, frames: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if frames.ndim != 5 or mask.shape != frames.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("Expected frames [B,T,C,H,W] and a Boolean mask [B,T].")
        if not mask.any(dim=1).all():
            raise ValueError("Every sample must contain at least one valid frame.")
        batch, length = frames.shape[:2]
        valid_indices = mask.reshape(-1).nonzero(as_tuple=True)[0]
        # Invalid padding never enters ResNet or changes BatchNorm statistics.
        encoded = self.encoder(frames.reshape(-1, *frames.shape[2:])[valid_indices])
        if encoded.shape != (len(valid_indices), self.feature_dim):
            raise ValueError("Encoder returned an unexpected feature shape.")
        features = encoded.new_zeros(batch * length, self.feature_dim).index_copy(0, valid_indices, encoded)
        return features.reshape(batch, length, self.feature_dim)

    def classify_features(self, features: torch.Tensor, mask: torch.Tensor) -> dict:
        pooled, weights = self.pooling(features, mask)
        return {"logits": self.head(pooled), "weights": weights, "features": features}

    def forward(self, frames: torch.Tensor, mask: torch.Tensor) -> dict:
        return self.classify_features(self.encode(frames, mask), mask)


def build_model(config: dict, initialize_encoder: bool = True) -> FrameClassifier:
    from .common import project_path

    model = config["model"]
    weights = model.get("encoder_weights") if initialize_encoder else None
    return FrameClassifier(
        pooling=model["pooling"], pretrained=model["pretrained"] and initialize_encoder,
        attention_hidden=model["attention_hidden"],
        encoder_weights=project_path(weights) if weights else None,
    )
