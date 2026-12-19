"""End-to-end inference with small untrained fixtures, never optimizer steps."""

import copy
import csv

import pytest
import torch
from torch import nn

from ahu.common import write_json
from ahu.constants import CLASSES
from ahu.engine import run_evaluation, validate_checkpoint_manifest
from ahu.models import FrameClassifier
from ahu.robustness import analyze_predictions


def tiny_model(config, initialize_encoder=False):
    encoder = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
    model = config["model"]
    return FrameClassifier(
        encoder=encoder, feature_dim=3, pooling=model["pooling"], pretrained=False, attention_hidden=4,
        redundancy_threshold=model.get("redundancy_threshold", 0.9),
        redundancy_strength=model.get("redundancy_strength", 0.5),
        redundancy_learnable=model.get("redundancy_learnable", True),
        redundancy_semantic=model.get("redundancy_semantic", True),
    )


def test_checkpoint_evaluation_and_repetition_do_not_update_parameters(tiny_manifest, tiny_data, tmp_path, monkeypatch):
    import ahu.engine

    monkeypatch.setattr(ahu.engine, "build_model", tiny_model)

    def no_optimizer(*args, **kwargs):
        raise AssertionError("This test must never perform an optimizer step.")

    monkeypatch.setattr(torch.optim.AdamW, "step", no_optimizer)
    config = {
        "data": {"root": str(tiny_data), "manifest": "unused.json", "num_frames": 8, "image_size": 16, "num_workers": 0},
        "model": {"backbone": "resnet18", "pooling": "mean", "pretrained": False, "attention_hidden": 4, "encoder_weights": None},
        "train": {"seed": 42, "batch_size": 4, "amp": False},
    }
    checkpoints = []
    original_bytes = []
    for pooling in ("mean", "attention", "redundancy_attention"):
        config = copy.deepcopy(config)
        config["model"]["pooling"] = pooling
        if pooling == "redundancy_attention":
            config["model"].update(redundancy_threshold=0.7, redundancy_strength=0.65, redundancy_learnable=True, redundancy_semantic=False)
        folder = tmp_path / pooling
        folder.mkdir()
        write_json(folder / "manifest.json", tiny_manifest)
        model = tiny_model(config).eval()
        checkpoint = {"format_version": 1, "classes": list(CLASSES), "config": config, "model": model.state_dict(), "manifest_fingerprint": tiny_manifest["fingerprint"]}
        path = folder / "untrained_fixture.pt"
        torch.save(checkpoint, path)
        checkpoints.append(str(path))
        original_bytes.append(path.read_bytes())
    run_evaluation(checkpoints[0], str(tmp_path / "eval"), device_name="cpu", num_workers=0)
    run_evaluation(checkpoints[-1], str(tmp_path / "eval_redundancy"), device_name="cpu", num_workers=0)
    output = tmp_path / "stress"
    output.mkdir()
    summary = analyze_predictions(checkpoints, output, device_name="cpu", num_workers=0, copies=(0, 1, 2))
    assert len(summary["models"]) == 3
    anchors_by_model = []
    for report in summary["models"]:
        assert report["uniform_repetition_max_logit_error"] < 1e-5
        zero = report["conditions"][0]
        assert zero["prediction_flip_rate"] == 0
        assert zero["mean_probability_l1_change"] == 0
        assert zero["delta_top3"] == 0
        with (output / report["model"] / "per_sample.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        anchors_by_model.append([(row["sample_id"], row["extra_copies"], row["anchor_frame"]) for row in rows])
    assert anchors_by_model[0] == anchors_by_model[1] == anchors_by_model[2]
    for path, original in zip(checkpoints, original_bytes):
        assert __import__("pathlib").Path(path).read_bytes() == original


def test_mismatched_split_is_rejected(tiny_manifest):
    with pytest.raises(ValueError, match="manifest differ"):
        validate_checkpoint_manifest({"manifest_fingerprint": "different"}, tiny_manifest)
