"""Configuration, portable paths, and report serialization."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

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
    if config["model"].get("backbone") != "resnet18":
        raise ValueError("This framework implements the resnet18 backbone.")
    if config["model"].get("pooling") not in {"mean", "attention", "redundancy_attention"}:
        raise ValueError("pooling must be mean, attention, or redundancy_attention.")
    if config["model"]["pooling"] == "redundancy_attention":
        for key, default, upper_inclusive in (
            ("redundancy_threshold", 0.9, False),
            ("redundancy_strength", 0.5, True),
        ):
            value = config["model"].get(key, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"model.{key} must be a finite number.")
            if value < 0 or value > 1 or (not upper_inclusive and value == 1):
                interval = "[0,1]" if upper_inclusive else "[0,1)"
                raise ValueError(f"model.{key} must be in {interval}.")
        for key in ("redundancy_learnable", "redundancy_semantic"):
            if not isinstance(config["model"].get(key, True), bool):
                raise ValueError(f"model.{key} must be a Boolean.")
        if config["model"].get("redundancy_learnable", True) and config["model"].get("redundancy_strength", 0.5) in (0, 1):
            raise ValueError("model.redundancy_strength must be strictly between 0 and 1 when redundancy_learnable is true.")
    for key in ("image_size", "num_frames"):
        if int(config["data"][key]) < 1:
            raise ValueError(f"data.{key} must be positive.")
    if int(config["train"]["epochs"]) < 1 or int(config["train"]["batch_size"]) < 1:
        raise ValueError("epochs and batch_size must be positive.")
    return config


def write_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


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
