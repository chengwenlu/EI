"""End-to-end inference with small untrained fixtures, never optimizer steps."""

import copy
import csv
import json

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from ahu.common import write_json
from ahu.constants import CLASSES
from ahu.engine import run_evaluation, validate_checkpoint_manifest
from ahu.metadata import manifest_fingerprint
from ahu.models import FrameClassifier
from ahu.natural import analyze_natural_pairs, prepare_natural_pairs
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
        maxsoft_density=model.get("maxsoft_density", "none"),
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
    for pooling in ("mean", "attention", "redundancy_attention", "group_attention"):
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
    assert len(summary["models"]) == 4
    assert len(summary["paired_correct_to_wrong"]) == 6
    assert summary["models"][-1]["conditions"][-1]["prediction_flip_rate"] == 0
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
    assert all(anchors == anchors_by_model[0] for anchors in anchors_by_model[1:])
    for path, original in zip(checkpoints, original_bytes):
        assert __import__("pathlib").Path(path).read_bytes() == original


def test_mismatched_split_is_rejected(tiny_manifest):
    with pytest.raises(ValueError, match="manifest differ"):
        validate_checkpoint_manifest({"manifest_fingerprint": "different"}, tiny_manifest)


@pytest.mark.parametrize("pooling", ["group_attention", "maxsoft"])
def test_natural_evaluation_uses_one_real_eight_frame_pair(tiny_manifest, tiny_data, tmp_path, monkeypatch, pooling):
    import ahu.engine

    monkeypatch.setattr(ahu.engine, "build_model", tiny_model)
    sample = next(row for row in tiny_manifest["samples"] if row["sample_id"] in tiny_manifest["splits"]["val"])
    images = np.random.default_rng(41).integers(0, 256, (16, 64, 64, 3), dtype=np.uint8)
    images[2] = images[0]
    sample["frames"] = [f"{sample['folder']}/natural{index:02}.png" for index in range(len(images))]
    for path, image in zip(sample["frames"], images):
        Image.fromarray(image).save(tiny_data / path)
    tiny_manifest["fingerprint"] = manifest_fingerprint(tiny_manifest)
    pairs_path = tmp_path / "shared_pairs.json"
    pairs = prepare_natural_pairs(tiny_manifest, tiny_data, pairs_path)
    assert prepare_natural_pairs(tiny_manifest, tiny_data, pairs_path) == pairs
    pair, = pairs["pairs"]
    for condition in ("low", "high"):
        assert [index // 2 for index in pair[condition]["indices"]] == list(range(8))
    assert pair["low"]["max_pair_ssim"] < 0.90 <= pair["high"]["max_pair_ssim"]

    config = {
        "data": {"root": str(tiny_data), "num_frames": 8, "image_size": 16, "num_workers": 0},
        "model": {"backbone": "resnet18", "pooling": pooling, "maxsoft_density": "visual_class"},
        "train": {"seed": 42, "batch_size": 4},
    }
    checkpoint = tmp_path / "model.pt"
    manifest = tmp_path / "manifest.json"
    write_json(manifest, tiny_manifest)
    torch.save({"format_version": 1, "classes": list(CLASSES), "config": config,
                "model": tiny_model(config).state_dict(), "manifest_fingerprint": tiny_manifest["fingerprint"]}, checkpoint)
    result = analyze_natural_pairs([str(checkpoint)], tmp_path / "natural", pairs_path, manifest_path=str(manifest), device_name="cpu")
    assert result["num_samples"] == 1 and result["fewer_than_eight_frames"] == len(tiny_manifest["splits"]["val"]) - 1
    model, = result["models"]
    assert model["pooling"] == pooling and set(model["conditions"]) == {"low", "high"}
    if pooling == "maxsoft":
        diagnostics = tmp_path / "natural/01_maxsoft/high/frame_diagnostics.jsonl"
        row, = [json.loads(line) for line in diagnostics.read_text(encoding="utf-8").splitlines()]
        assert row["sample_id"] == sample["sample_id"] and len(row["evidence_frame_paths"]) == 13


@pytest.mark.parametrize("density", ["none", "visual", "visual_class"])
def test_maxsoft_repetition_and_diagnostics(tiny_manifest, tiny_data, tmp_path, monkeypatch, density):
    import ahu.engine

    monkeypatch.setattr(ahu.engine, "build_model", tiny_model)
    config = {
        "data": {"root": str(tiny_data), "num_frames": 8, "image_size": 16, "num_workers": 0},
        "model": {"backbone": "resnet18", "pooling": "maxsoft", "maxsoft_density": density},
        "train": {"seed": 42, "batch_size": 4},
    }
    checkpoint = tmp_path / "model.pt"
    write_json(tmp_path / "manifest.json", tiny_manifest)
    torch.save({"format_version": 1, "classes": list(CLASSES), "config": config,
                "model": tiny_model(config).state_dict(), "manifest_fingerprint": tiny_manifest["fingerprint"]}, checkpoint)
    run_evaluation(str(checkpoint), str(tmp_path / "eval"), device_name="cpu")
    assert (tmp_path / "eval/frame_diagnostics.jsonl").is_file()
    output = tmp_path / "copies"
    output.mkdir()
    report = analyze_predictions([str(checkpoint)], output, device_name="cpu", copies=(0, 1, 2, 4, 8))
    model, = report["models"]
    assert model["maxsoft_density"] == density and model["anchor_weight_semantics"] == "not_applicable"
    for condition in model["conditions"]:
        assert condition["mean_anchor_group_weight"] is None
        assert condition["prediction_flip_rate"] == 0
        assert condition["correct_to_wrong_count"] == 0
    rows = [json.loads(line) for line in (output / "01_maxsoft/frame_diagnostics.jsonl").read_text(encoding="utf-8").splitlines()]
    for row in rows:
        assert len(row["frame_paths"]) == 3 + row["extra_copies"]
        assert len(row["surrogate_gradient_weights"]) == len(row["frame_logits"]) == len(row["redundancy_density"]) == len(row["frame_paths"])
        torch.testing.assert_close(torch.tensor(row["surrogate_gradient_weights"]).sum(dim=0), torch.ones(13))
        assert all(index in row["valid_frame_positions"] for index in row["evidence_frame_positions"])
