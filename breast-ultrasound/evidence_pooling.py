"""Independent spatial and temporal readouts for MC3-18 feature maps."""

import torch
from torch import nn
from torch.nn import functional as F


POOLING = ("mean", "lateral", "support", "both", "spatial_control", "temporal_control")


def lateral_contrast(x):
    """Signed differences from same-row offsets ±2, ±3, ±4, excluding missing neighbors."""
    width = x.shape[-1]
    offsets = (-4, -3, -2, 2, 3, 4)
    padded = F.pad(x, (4, 4))
    columns = torch.arange(width, device=x.device)
    counts = sum(((columns + d >= 0) & (columns + d < width)).int() for d in offsets)
    total = sum(padded[..., 4 + d:4 + d + width] for d in offsets)
    return torch.where(counts > 0, x - total / counts.clamp_min(1), 0.0)


class LateralReferencePool(nn.Module):
    """Score spatial sites with paired content and lateral contrast channels."""

    def __init__(self, channels, contrast=True, hidden=16):
        super().__init__()
        self.contrast = contrast
        self.project = nn.Conv3d(channels, 2 * hidden, 1, bias=False)
        self.score = nn.Conv3d(2 * hidden, 1, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def weights(self, x):
        content, reference = self.project(x).chunk(2, dim=1)
        if self.contrast:
            reference = lateral_contrast(reference)
        logits = self.score(torch.cat((content, reference), dim=1).tanh())
        scores = logits.flatten(-2).float().softmax(-1)
        return (0.5 * scores + 0.5 / scores.size(-1)).reshape_as(logits)

    def forward(self, x):
        return (x * self.weights(x)).sum((-1, -2)).transpose(1, 2)


class SupportedTemporalPool(nn.Module):
    """Gated MIL with local support and a clip-wide soft frequency correction."""

    def __init__(self, channels, correction=True, hidden=16):
        super().__init__()
        self.correction = correction
        self.project = nn.Linear(channels, 2 * hidden)
        self.score = nn.Linear(hidden, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    @staticmethod
    @torch.no_grad()
    def log_prior(z):
        # Estimate support from the observed clip, with no gradient incentive
        # to manufacture agreement or diversity. Keep similarities in FP32.
        with torch.autocast(device_type=z.device.type, enabled=False):
            unit = F.normalize(z.float(), dim=-1, eps=1e-6)
            similarity = (unit @ unit.transpose(1, 2)).clamp(-1, 1)
            kernel = ((similarity - 1) / 0.1).exp()
            kernel.diagonal(dim1=1, dim2=2).fill_(1)
            adjacent = kernel.diagonal(offset=1, dim1=1, dim2=2)
            support = torch.maximum(F.pad(adjacent, (0, 1)), F.pad(adjacent, (1, 0)))
            return (0.25 + 0.75 * support).log() - 0.5 * kernel.sum(-1).log()

    def weights(self, z):
        content, gate = self.project(F.layer_norm(z, (z.size(-1),))).chunk(2, dim=-1)
        logits = self.score(content.tanh() * gate.sigmoid()).squeeze(-1).float()
        if self.correction:
            logits = logits + self.log_prior(z)
        return 0.5 * logits.softmax(-1) + 0.5 / z.size(1)

    def forward(self, z):
        return (z * self.weights(z).unsqueeze(-1)).sum(1)


class EvidencePool(nn.Module):
    """Drop-in replacement for the global average, before the original dropout and fc."""

    def __init__(self, channels, variant, seed):
        super().__init__()
        if variant not in POOLING:
            raise ValueError(f"Unknown pooling variant: {variant}")
        self.spatial = self.temporal = None
        # Build on CPU before model.to(). A and A+B must share A's initial
        # parameters, likewise B. Preserve the base model's dropout RNG.
        with torch.random.fork_rng(devices=[]):
            if variant in ("lateral", "both", "spatial_control"):
                torch.random.default_generator.manual_seed((seed + 1) % (2 ** 64))
                self.spatial = LateralReferencePool(channels, variant != "spatial_control")
            if variant in ("support", "both", "temporal_control"):
                torch.random.default_generator.manual_seed((seed + 2) % (2 ** 64))
                self.temporal = SupportedTemporalPool(channels, variant != "temporal_control")

    def forward(self, x):
        z = self.spatial(x) if self.spatial is not None else x.mean((-1, -2)).transpose(1, 2)
        pooled = self.temporal(z) if self.temporal is not None else z.mean(1)
        return pooled[:, :, None, None, None]
