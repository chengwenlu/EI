"""Video backbones with two-class heads and strict official-weight loading."""

from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet50
from torchvision.models.video import mc3_18, mvit_v2_s, r2plus1d_18, r3d_18, swin3d_t
from torchvision.ops import StochasticDepth

from backbone_specs import BACKBONES, backbone_spec
from evidence_pooling import EvidencePool, POOLING


BUILDERS = {"r3d18": r3d_18, "r2plus1d18": r2plus1d_18, "mc3_18": mc3_18,
            "swin3d_t": swin3d_t, "mvit_v2_s": mvit_v2_s}


class TemporalShift(nn.Module):
    """Bidirectional shift before a residual branch's first convolution.

    Follows Lin et al., ICCV 2019, shift_div=8, blockres, without temporal pooling.
    The out-of-place tensor operations preserve autograd and isolate video batches.
    """

    def __init__(self, net, num_frames, fold_div=8):
        super().__init__()
        self.net, self.num_frames, self.fold_div = net, num_frames, fold_div

    def forward(self, frames):
        count, channels, height, width = frames.shape
        if count % self.num_frames:
            raise ValueError("TSM frame batches must contain complete videos.")
        clips = frames.reshape(-1, self.num_frames, channels, height, width)
        shifted = torch.zeros_like(clips)
        fold = channels // self.fold_div
        shifted[:, :-1, :fold] = clips[:, 1:, :fold]
        shifted[:, 1:, fold:2 * fold] = clips[:, :-1, fold:2 * fold]
        shifted[:, :, 2 * fold:] = clips[:, :, 2 * fold:]
        return self.net(shifted.reshape(count, channels, height, width))


class TSMResNet50(nn.Module):
    """ResNet50 + blockres TSM, frame classifier, and average logit consensus."""

    def __init__(self, num_frames=16, dropout=0.3):
        super().__init__()
        self.num_frames = num_frames
        self.base_model = resnet50(weights=None)
        for stage in (self.base_model.layer1, self.base_model.layer2,
                      self.base_model.layer3, self.base_model.layer4):
            for block in stage:
                block.conv1 = TemporalShift(block.conv1, num_frames)
        feature_dim = self.base_model.fc.in_features
        self.base_model.fc = nn.Dropout(dropout)
        self.fc = nn.Linear(feature_dim, 2)

    def forward(self, videos):
        if videos.ndim != 5 or videos.shape[1] != 3 or videos.shape[2] != self.num_frames:
            raise ValueError(f"TSM expects [B,3,{self.num_frames},H,W].")
        batch, channels, frames, height, width = videos.shape
        frame_batch = videos.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
        logits = self.fc(self.base_model(frame_batch))
        return logits.reshape(batch, frames, 2).mean(dim=1)

    def load_official_backbone(self, checkpoint):
        state = checkpoint.get("state_dict", checkpoint)
        state = {key[len("module."):] if key.startswith("module.") else key: value
                 for key, value in state.items()}
        unused = set(state) - {key for key in state if key.startswith("base_model.")} - {"new_fc.weight", "new_fc.bias"}
        if unused:
            raise ValueError(f"Unexpected official TSM checkpoint keys: {sorted(unused)[:5]}")
        # The published 400-class head is intentionally replaced by our binary head.
        if "new_fc.weight" not in state or tuple(state["new_fc.weight"].shape) != (400, 2048):
            raise ValueError("Expected the official 400-class TSM-ResNet50 checkpoint.")
        backbone = {key[len("base_model."):]: value for key, value in state.items()
                    if key.startswith("base_model.")}
        self.base_model.load_state_dict(backbone, strict=True)


def classifier_module(model):
    if hasattr(model, "fc"):
        return model.fc
    if hasattr(model, "head"):
        return model.head
    raise ValueError("The model does not expose a supported classification head.")


def cached_weights_path(name):
    return Path(torch.hub.get_dir()) / "checkpoints" / backbone_spec(name)["url"].rsplit("/", 1)[1]


def build_backbone(name="r3d18", weights="kinetics400", weights_path=None, dropout=0.0, num_frames=16,
                   pooling="mean", seed=42):
    if name not in BACKBONES or weights not in ("kinetics400", "none"):
        raise ValueError("Select a registered backbone and kinetics400 or none weights.")
    if not 0 <= dropout < 1 or num_frames < 1:
        raise ValueError("Dropout must be in [0, 1); num_frames must be positive.")
    if pooling not in POOLING or (pooling != "mean" and name != "mc3_18"):
        raise ValueError("The pooling study requires MC3-18 and a registered pool.")
    if name == "mvit_v2_s" and num_frames != 16:
        raise ValueError("The official torchvision MViTv2-S architecture requires 16 frames.")
    model = TSMResNet50(num_frames, dropout) if name == "tsm_resnet50" else BUILDERS[name](weights=None)
    if name in ("swin3d_t", "mvit_v2_s"):
        # Public builders hard-code this keyword in some torchvision versions.
        # Rescale the weight-free modules instead, preserving the depth schedule.
        depth_modules = [module for module in model.modules() if isinstance(module, StochasticDepth)]
        maximum = max((module.p for module in depth_modules), default=0.0)
        if maximum:
            for module in depth_modules:
                module.p *= 0.1 / maximum
    if weights_path is not None or weights == "kinetics400":
        if weights_path is None:
            # Exact URLs are versioned in backbone_specs.py; never substitute ImageNet-only weights.
            state = torch.hub.load_state_dict_from_url(backbone_spec(name)["url"], map_location="cpu",
                                                       check_hash=name != "tsm_resnet50", weights_only=True)
        else:
            state = torch.load(Path(weights_path), map_location="cpu", weights_only=True)
        if name == "tsm_resnet50":
            model.load_official_backbone(state)
        else:
            model.load_state_dict(state, strict=True)
    if name in ("r3d18", "r2plus1d18", "mc3_18"):
        model.fc = nn.Linear(model.fc.in_features, 2)
        if pooling != "mean":
            model.avgpool = EvidencePool(model.fc.in_features, pooling, seed)
        if dropout:
            # Preserve the historical R3D checkpoint's fc.weight/fc.bias names.
            model.avgpool = nn.Sequential(model.avgpool, nn.Dropout(dropout))
    elif name in ("swin3d_t", "mvit_v2_s"):
        head = model.head if isinstance(model.head, nn.Linear) else model.head[-1]
        model.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(head.in_features, 2))
    return model


def build_resnet3d(weights="kinetics400", weights_path=None, dropout=0.0):
    """Compatibility entry point for existing R3D runs and checkpoints."""
    return build_backbone("r3d18", weights, weights_path, dropout)
