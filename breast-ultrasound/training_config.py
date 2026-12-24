"""Versioned training defaults; only WHBUS opts into the new protocol."""

from copy import deepcopy
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
LEGACY_AUGMENTATION = {"horizontal_flip": 0.5, "brightness": 0.1, "contrast": 0.1,
                       "rotation_degrees": 0.0, "crop_scale_min": 1.0}
LEGACY_DEFAULTS = {
    "protocol": "legacy", "num_frames": 16, "image_size": 112, "batch_size": 4,
    "epochs": 50, "num_workers": 4, "seed": 42, "learning_rate": 1e-4,
    "weight_decay": 1e-4, "weights": "kinetics400", "selection_metric": "auc",
    "backbone_lr_multiplier": 1.0, "dropout": 0.0, "label_smoothing": 0.0,
    "gradient_clip_norm": 0.0, "warmup_epochs": 0, "warmup_start_factor": 0.1,
    "min_lr_factor": 0.0, "early_stopping_patience": 0, "min_epochs": 0,
    "early_stopping_min_delta": 0.0, "exclude_norm_bias_decay": False,
    "augmentation": LEGACY_AUGMENTATION,
}
IMMUTABLE_SETTINGS = tuple(key for key in LEGACY_DEFAULTS if key not in ("num_workers", "weights")) + ("amp",)


def training_defaults(dataset, protocol=None):
    if dataset not in ("whbus", "miccai-buv"):
        raise ValueError(f"Unknown dataset: {dataset}")
    protocol = protocol or ("whbus_v1" if dataset == "whbus" else "legacy")
    config = deepcopy(LEGACY_DEFAULTS)
    if protocol == "whbus_v1":
        if dataset != "whbus":
            raise ValueError("whbus_v1 is exclusively for WHBUS.")
        saved = json.loads((HERE / "configs" / "whbus_v1.json").read_text(encoding="utf-8"))
        if saved.pop("schema_version") != 1 or saved.pop("dataset") != dataset:
            raise ValueError("Invalid WHBUS protocol file.")
        config.update(saved)
    elif protocol != "legacy":
        raise ValueError(f"Unknown training protocol: {protocol}")
    return config


def default_output(dataset, seed=42, protocol=None):
    protocol = protocol or training_defaults(dataset)["protocol"]
    parent = HERE / "runs" / dataset
    if protocol != "legacy":
        parent = parent / protocol
    return parent / f"r3d18_seed{seed}"
