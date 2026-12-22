"""Configuration, portable paths, and report serialization."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import tempfile

from .constants import BACKBONES, POOLING_MODES

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_config(path: str | Path) -> dict:
    import yaml

    with project_path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict) or not {"data", "model", "train"} <= config.keys():
        raise ValueError("Config must contain data, model, and train sections.")
    validate_model_config(config["model"])
    for key in ("image_size", "num_frames"):
        if int(config["data"][key]) < 1:
            raise ValueError(f"data.{key} must be positive.")
    if int(config["train"]["epochs"]) < 1 or int(config["train"]["batch_size"]) < 1:
        raise ValueError("epochs and batch_size must be positive.")
    validate_training_config(config)
    return config


def validate_model_config(model: dict) -> None:
    if model.get("backbone") not in BACKBONES:
        raise ValueError(f"model.backbone must be one of {', '.join(BACKBONES)}.")
    pooling = model.get("pooling")
    if pooling not in POOLING_MODES:
        raise ValueError(f"model.pooling must be one of {', '.join(POOLING_MODES)}.")
    if pooling == "redundancy_attention":
        for key, default, upper_inclusive in (
            ("redundancy_threshold", 0.9, False),
            ("redundancy_strength", 0.5, True),
        ):
            value = model.get(key, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"model.{key} must be a finite number.")
            if value < 0 or value > 1 or (not upper_inclusive and value == 1):
                interval = "[0,1]" if upper_inclusive else "[0,1)"
                raise ValueError(f"model.{key} must be in {interval}.")
        for key in ("redundancy_learnable", "redundancy_semantic"):
            if not isinstance(model.get(key, True), bool):
                raise ValueError(f"model.{key} must be a Boolean.")
        if model.get("redundancy_learnable", True) and model.get("redundancy_strength", 0.5) in (0, 1):
            raise ValueError("model.redundancy_strength must be strictly between 0 and 1 when redundancy_learnable is true.")
    if pooling == "group_attention":
        for key, default in (("group_visual_threshold", 0.90), ("group_class_threshold", 0.95)):
            value = model.get(key, default)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"model.{key} must be a finite number in [0,1].")
    if pooling == "maxsoft":
        validate_maxsoft_config(model)


def validate_maxsoft_config(model: dict) -> None:
    if model.get("maxsoft_density", "none") not in {"none", "visual", "visual_class"}:
        raise ValueError("model.maxsoft_density must be none, visual, or visual_class.")
    for key, default in (("maxsoft_beta", 1.0), ("maxsoft_strength", 1.0), ("maxsoft_threshold", 0.90)):
        value = model.get(key, default)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"model.{key} must be a finite number.")
        if key == "maxsoft_beta" and value <= 0:
            raise ValueError("model.maxsoft_beta must be positive.")
        if key == "maxsoft_strength" and value < 0:
            raise ValueError("model.maxsoft_strength must be nonnegative.")
        if key == "maxsoft_threshold" and not 0 <= value < 1:
            raise ValueError("model.maxsoft_threshold must be in [0,1).")


def validate_training_config(config: dict) -> None:
    """Validate optional training controls without changing legacy defaults."""
    data, model, train = (config[key] for key in ("data", "model", "train"))
    policy = train.get("encoder_policy", "full")
    if policy not in {"full", "frozen", "layer4_after_warmup"}:
        raise ValueError("train.encoder_policy must be full, frozen, or layer4_after_warmup.")
    if policy == "layer4_after_warmup" and model.get("backbone", "resnet18") not in ("resnet18", "resnet34"):
        raise ValueError("layer4_after_warmup requires a ResNet backbone. Use full or frozen for other encoders.")
    if train.get("selection_metric", "top3") not in {"top1", "top3"}:
        raise ValueError("train.selection_metric must be top1 or top3.")
    for key, default in (("warmup_epochs", 0), ("early_stopping_patience", 0)):
        value = train.get(key, default)
        if type(value) is not int or value < 0:
            raise ValueError(f"train.{key} must be a nonnegative integer.")
    warmup = train.get("warmup_epochs", 0)
    if warmup and policy != "layer4_after_warmup":
        raise ValueError("warmup_epochs requires encoder_policy=layer4_after_warmup.")
    if warmup >= train["epochs"]:
        raise ValueError("warmup_epochs must be less than epochs.")
    for key in ("learning_rate", "warmup_learning_rate", "encoder_learning_rate"):
        value = train.get(key, train["learning_rate"])
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"train.{key} must be a positive finite number.")
    value = train["weight_decay"]
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("train.weight_decay must be a nonnegative finite number.")
    if type(train.get("freeze_batch_norm", False)) is not bool:
        raise ValueError("train.freeze_batch_norm must be Boolean.")
    dropout = model.get("dropout", 0.0)
    if type(dropout) not in (int, float) or not math.isfinite(dropout) or not 0 <= dropout < 1:
        raise ValueError("model.dropout must be a finite number in [0,1).")
    validate_augmentation(data.get("augmentation"))


def validate_augmentation(settings: dict | None) -> None:
    if settings is None:
        return
    if not isinstance(settings, dict) or type(settings.get("enabled", False)) is not bool:
        raise ValueError("data.augmentation must be a mapping with a Boolean enabled value.")
    for key, default, upper in (("rotation_degrees", 5.0, 180), ("brightness", 0.1, 1), ("contrast", 0.1, 1)):
        value = settings.get(key, default)
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= upper:
            raise ValueError(f"data.augmentation.{key} must be finite and in [0,{upper}].")


def write_json(path: str | Path, value, *, atomic: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if not atomic:
        path.write_text(content, encoding="utf-8")
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False, mode="w", encoding="utf-8") as handle:
            temporary = Path(handle.name)
            handle.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def digest(value) -> str:
    content = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def stable_seed(seed: int, sample_id: str) -> int:
    return int.from_bytes(hashlib.blake2b(f"{seed}:{sample_id}".encode(), digest_size=8).digest(), "big")


def plotting_pyplot():
    import os

    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "artifacts" / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def new_output_dir(path: str | Path) -> Path:
    """Allow an existing empty directory, but never overwrite an experiment."""
    path = project_path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}. Select a new --output.")
    path.mkdir(parents=True, exist_ok=True)
    return path
