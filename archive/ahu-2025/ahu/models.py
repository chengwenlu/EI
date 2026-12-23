"""Frame encoders with masked attention and redundancy-aware aggregation."""

from __future__ import annotations

from pathlib import Path
import math

import torch
from torch import nn
from torch.nn import functional as F

from .backbones import make_frame_encoder
from .common import validate_maxsoft_config


class MaskedPooling(nn.Module):
    def __init__(self, feature_dim: int, mode: str = "mean", hidden: int = 128):
        super().__init__()
        if mode not in {"mean", "attention"}:
            raise ValueError("Pooling mode must be mean or attention.")
        self.mode = mode
        self.scorer = nn.Sequential(nn.Linear(feature_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1)) if mode == "attention" else None

    @staticmethod
    def _cosine_similarity(values):
        # Scaling before normalization protects very small/large finite vectors.
        scale = values.abs().amax(dim=-1, keepdim=True)
        normalized = F.normalize(values / scale.masked_fill(scale == 0, 1), dim=-1)
        # Unit-vector squared distance gives cosine similarity. Direct cdist
        # makes identical copies exactly 1 even near a strict visual threshold.
        distance = torch.cdist(normalized, normalized, compute_mode="donot_use_mm_for_euclid_dist")
        similarity = 1 - 0.5 * distance.square()
        zero = scale.squeeze(-1) == 0
        similarity = similarity.masked_fill(zero.unsqueeze(2) | zero.unsqueeze(1), 0)
        return similarity.masked_fill(zero.unsqueeze(2) & zero.unsqueeze(1), 1).clamp(-1, 1)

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


class _MaxsoftFunction(torch.autograd.Function):
    """Maxsoft's hard forward with the explicitly specified soft surrogate.

    The forward/backward split follows Jafarinia et al., NeurIPS 2025,
    https://github.com/jafarinia/maxsoft. Density correction is our AHU variant.
    """

    @staticmethod
    def forward(ctx, frame_logits, mask, gradient_weights):
        ctx.save_for_backward(gradient_weights)
        return frame_logits.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(dim=1)

    @staticmethod
    def backward(ctx, grad_output):
        gradient_weights, = ctx.saved_tensors
        return grad_output.unsqueeze(1) * gradient_weights, None, None


class MaxsoftPooling(nn.Module):
    """Classwise max scores with optional redundancy-corrected soft backward."""

    def __init__(self, density: str = "none", beta: float = 1.0, strength: float = 1.0,
                 threshold: float = 0.90):
        super().__init__()
        validate_maxsoft_config({"maxsoft_density": density, "maxsoft_beta": beta,
                                 "maxsoft_strength": strength, "maxsoft_threshold": threshold})
        self.mode = "maxsoft"
        self.density = density
        self.beta, self.strength, self.threshold = float(beta), float(strength), float(threshold)

    def forward(self, features: torch.Tensor, mask: torch.Tensor, frame_logits: torch.Tensor) -> dict:
        if features.ndim != 3 or mask.shape != features.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("Expected features [B,T,D] and a Boolean mask [B,T].")
        if not mask.any(dim=1).all():
            raise ValueError("Every sample must contain at least one valid frame.")
        if frame_logits.ndim != 3 or frame_logits.shape[:2] != mask.shape or frame_logits.shape[-1] < 1:
            raise ValueError("Maxsoft requires frame_logits [B,T,C].")
        with torch.autocast(device_type=features.device.type, enabled=False):
            scores = frame_logits.float().masked_fill(~mask.unsqueeze(-1), 0)
            with torch.no_grad():
                density = torch.ones_like(mask, dtype=torch.float32)
                if self.density != "none":
                    clean = features.detach().float().masked_fill(~mask.unsqueeze(-1), 0)
                    similarity = MaskedPooling._cosine_similarity(clean)
                    affinity = ((similarity - self.threshold) / (1 - self.threshold)).clamp(0, 1)
                    if self.density == "visual_class":
                        probabilities = scores.detach().softmax(dim=-1)
                        affinity = affinity * MaskedPooling._cosine_similarity(probabilities).clamp(0, 1)
                    valid_pairs = mask.unsqueeze(2) & mask.unsqueeze(1)
                    diagonal = torch.eye(mask.shape[1], device=mask.device, dtype=torch.bool)
                    affinity = affinity.masked_fill(~valid_pairs | diagonal.unsqueeze(0), 0)
                    density = 1 + affinity.sum(dim=-1)
                gradient_scores = self.beta * scores.detach() - self.strength * density.log().unsqueeze(-1)
                gradient_weights = gradient_scores.masked_fill(~mask.unsqueeze(-1), -torch.inf).softmax(dim=1)
                evidence_indices = scores.masked_fill(~mask.unsqueeze(-1), -torch.inf).argmax(dim=1)
            logits = _MaxsoftFunction.apply(scores, mask, gradient_weights)
        return {"logits": logits, "weights": None, "frame_logits": scores,
                "gradient_weights": gradient_weights, "redundancy_density": density.masked_fill(~mask, 0),
                "evidence_frame_indices": evidence_indices}


class RedundancyAwarePooling(MaskedPooling):
    """Correct attention mass using visual and predicted-class agreement.

    Similarities are detached task-evidence estimates. Classification gradients
    still train the encoder, shared classifier, attention scorer and strength.
    """

    def __init__(self, feature_dim: int, hidden: int = 128, threshold: float = 0.9,
                 strength: float = 0.5, learnable: bool = True, semantic: bool = True):
        if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 <= threshold < 1:
            raise ValueError("threshold must be a finite number in [0,1).")
        if type(strength) not in (int, float) or not math.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError("strength must be a finite number in [0,1].")
        if type(learnable) is not bool or type(semantic) is not bool:
            raise ValueError("learnable and semantic must be Boolean values.")
        if learnable and not 0 < strength < 1:
            raise ValueError("Learnable strength must be initialized strictly between 0 and 1.")
        super().__init__(feature_dim, mode="attention", hidden=hidden)
        self.mode = "redundancy_attention"
        self.threshold = float(threshold)
        self.semantic = semantic
        self.learnable = learnable
        if learnable:
            self.strength_logit = nn.Parameter(torch.tensor(math.log(strength / (1 - strength))))
        else:
            self.register_buffer("fixed_strength", torch.tensor(float(strength)))

    @property
    def correction_strength(self):
        return self.strength_logit.float().sigmoid() if self.learnable else self.fixed_strength.float()

    def forward(self, features: torch.Tensor, mask: torch.Tensor, frame_logits: torch.Tensor | None = None):
        if features.ndim != 3 or mask.shape != features.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("Expected features [B,T,D] and a Boolean mask [B,T].")
        if not mask.any(dim=1).all():
            raise ValueError("Every sample must contain at least one valid frame.")
        clean = features.masked_fill(~mask.unsqueeze(-1), 0)
        scorer_input = clean.to(dtype=self.scorer[0].weight.dtype)
        scores = self.scorer(scorer_input).squeeze(-1).float()
        # Disable outer AMP for pairwise products, probability normalization and
        # log-density. Very similar frames need float32 resolution near threshold.
        with torch.autocast(device_type=features.device.type, enabled=False):
            detached = clean.detach().float()
            similarity = self._cosine_similarity(detached)
            visual = (1 - (1 - similarity) / (1 - self.threshold)).clamp(0, 1)
            affinity = visual
            if self.semantic:
                if (frame_logits is None or frame_logits.ndim != 3
                        or frame_logits.shape[:2] != mask.shape or frame_logits.shape[-1] < 1):
                    raise ValueError("Semantic correction requires frame_logits [B,T,C].")
                logits = frame_logits.detach().float().masked_fill(~mask.unsqueeze(-1), 0)
                probabilities = torch.softmax(logits, dim=-1)
                agreement = self._cosine_similarity(probabilities)
                affinity = visual * agreement.clamp(0, 1)
            valid_pairs = mask.unsqueeze(2) & mask.unsqueeze(1)
            diagonal = torch.eye(features.shape[1], device=features.device, dtype=torch.bool)
            affinity = affinity.masked_fill(~valid_pairs | diagonal.unsqueeze(0), 0)
            density = 1 + affinity.sum(dim=-1)
            corrected_scores = scores - self.correction_strength.float() * density.log()
            weights = torch.softmax(corrected_scores.masked_fill(~mask, -torch.inf), dim=1)
            base_weights = torch.softmax(scores.masked_fill(~mask, -torch.inf), dim=1)
            pooled = (clean.float() * weights.unsqueeze(-1)).sum(dim=1).to(features.dtype)
        diagnostics = {
            "base_weights": base_weights,
            "redundancy_density": density.masked_fill(~mask, 0),
            "redundancy_affinity": affinity,
            "correction_strength": self.correction_strength,
        }
        return pooled, weights, diagnostics


class FrameGroupAttention(MaskedPooling):
    """Give each complete-link group the score and feature of its best frame."""

    def __init__(self, feature_dim: int, hidden: int = 128, visual_threshold: float = 0.90,
                 class_threshold: float = 0.95):
        for threshold in (visual_threshold, class_threshold):
            if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError("Group similarity thresholds must be finite numbers in [0,1].")
        super().__init__(feature_dim, mode="attention", hidden=hidden)
        self.mode = "group_attention"
        self.semantic = True
        self.visual_threshold = visual_threshold
        self.class_threshold = class_threshold

    @staticmethod
    def _representatives(order, matches):
        # Groups are created in descending score order, so the first eligible
        # group already has the most important representative.
        representatives = [-1] * len(order)
        groups = []
        for frame in order:
            if frame == -1:
                continue
            for members in groups:
                if all(matches[frame][peer] for peer in members):
                    representatives[frame] = members[0]
                    members.append(frame)
                    break
            else:
                representatives[frame] = frame
                groups.append([frame])
        return representatives

    def forward(self, features: torch.Tensor, mask: torch.Tensor, frame_logits: torch.Tensor):
        if features.ndim != 3 or mask.shape != features.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("Expected features [B,T,D] and a Boolean mask [B,T].")
        if not mask.any(dim=1).all():
            raise ValueError("Every sample must contain at least one valid frame.")
        if frame_logits is None or frame_logits.ndim != 3 or frame_logits.shape[:2] != mask.shape or not frame_logits.shape[-1]:
            raise ValueError("Frame groups require frame_logits [B,T,C].")

        with torch.autocast(device_type=features.device.type, enabled=False):
            clean = features.float().masked_fill(~mask.unsqueeze(-1), 0)
            positions = torch.arange(mask.shape[1], device=features.device)
            with torch.no_grad():
                visual = self._cosine_similarity(clean.detach())
                probabilities = frame_logits.detach().float().masked_fill(~mask.unsqueeze(-1), 0).softmax(dim=-1)
                predicted = probabilities.argmax(dim=-1)
                matches = ((visual >= self.visual_threshold)
                           & (self._cosine_similarity(probabilities) >= self.class_threshold)
                           & (predicted.unsqueeze(2) == predicted.unsqueeze(1)))
                # Score each exact copy only once. Different GEMM batch shapes
                # can otherwise break what should be a tie between equal frames.
                exact = (clean.detach().unsqueeze(2) == clean.detach().unsqueeze(1)).all(dim=-1)
                earlier = positions <= positions.unsqueeze(1)
                copies = exact & matches & earlier & mask.unsqueeze(1)
                canonical = torch.where(copies, positions, mask.shape[1]).amin(dim=-1)
                is_leader = (canonical == positions) | (canonical == mask.shape[1])
                canonical = torch.where(copies & is_leader.unsqueeze(1), positions, mask.shape[1]).amin(dim=-1)
                canonical = torch.where(canonical < mask.shape[1], canonical, positions)
                unique = mask & (canonical == positions)

            unique_scores = self.scorer(clean[unique].to(self.scorer[0].weight.dtype)).squeeze(-1).float()
            scores = clean.new_zeros(mask.shape).masked_scatter(unique, unique_scores).gather(1, canonical)
            masked_scores = scores.masked_fill(~mask, -torch.inf)
            with torch.no_grad():
                order = torch.argsort(scores.detach().masked_fill(~unique, -torch.inf), dim=1, descending=True, stable=True)
                order = order.masked_fill(~unique.gather(1, order), -1)
                assignments = [self._representatives(row, pairs) for row, pairs in zip(order.tolist(), matches.tolist())]
                representatives = torch.tensor(assignments, dtype=torch.long, device=features.device).gather(1, canonical)
                representatives = representatives.masked_fill(~mask, -1)
                keep = representatives == positions
            weights = torch.softmax(masked_scores.masked_fill(~keep, -torch.inf), dim=1)
            pooled = (clean * weights.unsqueeze(-1)).sum(dim=1).to(features.dtype)
            base_weights = torch.softmax(masked_scores, dim=1)
        return pooled, weights, {"base_weights": base_weights, "group_representatives": representatives}


class FrameClassifier(nn.Module):
    def __init__(
        self, num_classes: int = 13, pooling: str = "mean", pretrained: bool = True,
        attention_hidden: int = 128, encoder_weights: str | Path | None = None,
        encoder: nn.Module | None = None, feature_dim: int = 512,
        redundancy_threshold: float = 0.9, redundancy_strength: float = 0.5,
        redundancy_learnable: bool = True, redundancy_semantic: bool = True,
        dropout: float = 0.0, backbone: str = "resnet18",
        group_visual_threshold: float = 0.90, group_class_threshold: float = 0.95,
        maxsoft_density: str = "none", maxsoft_beta: float = 1.0,
        maxsoft_strength: float = 1.0, maxsoft_threshold: float = 0.90,
    ):
        super().__init__()
        if type(dropout) not in (int, float) or not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("dropout must be a finite number in [0,1).")
        if encoder is None:
            encoder, feature_dim = make_frame_encoder(backbone, pretrained, encoder_weights)
        self.encoder = encoder
        self.feature_dim = feature_dim
        if pooling == "maxsoft":
            self.pooling = MaxsoftPooling(maxsoft_density, maxsoft_beta, maxsoft_strength, maxsoft_threshold)
        elif pooling == "redundancy_attention":
            self.pooling = RedundancyAwarePooling(feature_dim, attention_hidden, redundancy_threshold,
                                                 redundancy_strength, redundancy_learnable, redundancy_semantic)
        elif pooling == "group_attention":
            self.pooling = FrameGroupAttention(feature_dim, attention_hidden, group_visual_threshold, group_class_threshold)
        else:
            self.pooling = MaskedPooling(feature_dim, pooling, attention_hidden)
        self.head = nn.Linear(feature_dim, num_classes)
        # No state-dict parameters, preserving strict loading of old checkpoints.
        self.dropout = nn.Dropout(dropout)

    def encode(self, frames: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if frames.ndim != 5 or mask.shape != frames.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("Expected frames [B,T,C,H,W] and a Boolean mask [B,T].")
        if not mask.any(dim=1).all():
            raise ValueError("Every sample must contain at least one valid frame.")
        batch, length = frames.shape[:2]
        valid_indices = mask.reshape(-1).nonzero(as_tuple=True)[0]
        # Invalid padding never enters the encoder or changes BatchNorm statistics.
        encoded = self.encoder(frames.reshape(-1, *frames.shape[2:])[valid_indices])
        if encoded.shape != (len(valid_indices), self.feature_dim):
            raise ValueError("Encoder returned an unexpected feature shape.")
        features = encoded.new_zeros(batch * length, self.feature_dim).index_copy(0, valid_indices, encoded)
        return features.reshape(batch, length, self.feature_dim)

    def classify_features(self, features: torch.Tensor, mask: torch.Tensor) -> dict:
        if isinstance(self.pooling, MaxsoftPooling):
            with torch.autocast(device_type=features.device.type, enabled=False):
                clean = features.float().masked_fill(~mask.unsqueeze(-1), 0)
                frame_logits = F.linear(self.dropout(clean), self.head.weight.float(), self.head.bias.float())
                return {**self.pooling(features, mask, frame_logits), "features": features}
        if isinstance(self.pooling, (RedundancyAwarePooling, FrameGroupAttention)):
            if features.ndim != 3 or mask.shape != features.shape[:2] or mask.dtype != torch.bool:
                raise ValueError("Expected features [B,T,D] and a Boolean mask [B,T].")
            frame_logits = None
            if self.pooling.semantic:
                with torch.no_grad(), torch.autocast(device_type=features.device.type, enabled=False):
                    semantic_features = features.detach().float().masked_fill(~mask.unsqueeze(-1), 0)
                    frame_logits = F.linear(semantic_features, self.head.weight.float(), self.head.bias.float())
            pooled, weights, diagnostics = self.pooling(features, mask, frame_logits)
            return {"logits": self.head(self.dropout(pooled)), "weights": weights, "features": features, **diagnostics}
        pooled, weights = self.pooling(features, mask)
        return {"logits": self.head(self.dropout(pooled)), "weights": weights, "features": features}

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
        redundancy_threshold=model.get("redundancy_threshold", 0.9),
        redundancy_strength=model.get("redundancy_strength", 0.5),
        redundancy_learnable=model.get("redundancy_learnable", True),
        redundancy_semantic=model.get("redundancy_semantic", True),
        dropout=model.get("dropout", 0.0),
        backbone=model.get("backbone", "resnet18"),
        group_visual_threshold=model.get("group_visual_threshold", 0.90),
        group_class_threshold=model.get("group_class_threshold", 0.95),
        maxsoft_density=model.get("maxsoft_density", "none"),
        maxsoft_beta=model.get("maxsoft_beta", 1.0),
        maxsoft_strength=model.get("maxsoft_strength", 1.0),
        maxsoft_threshold=model.get("maxsoft_threshold", 0.90),
    )
