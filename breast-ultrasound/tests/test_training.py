import csv
from collections import OrderedDict
import json
from pathlib import Path
import tempfile

import pytest
import torch
from torch import nn

import train
from test_dataset import make_whbus


def tiny_resnet_replacement(*args, **kwargs):
    return nn.Sequential(OrderedDict([
        ("stem", nn.Conv3d(3, 4, 3, padding=1)), ("relu", nn.ReLU()),
        ("pool", nn.AdaptiveAvgPool3d(1)), ("flatten", nn.Flatten()),
        ("dropout", nn.Dropout(0.25)), ("fc", nn.Linear(4, 2))]))


def arguments(root, output, epochs=2):
    return ["--dataset", "whbus", "--protocol", "legacy", "--data-root", str(root), "--output", str(output),
            "--weights", "none", "--device", "cpu", "--num-workers", "0", "--epochs", str(epochs),
            "--batch-size", "2", "--num-frames", "4", "--image-size", "16"]


def test_data_check_avoids_model_initialization(tmp_path, monkeypatch):
    root = make_whbus(tmp_path / "WHBUS")
    output = tmp_path / "outputs"
    def unexpected_model(*args, **kwargs):
        raise AssertionError("Data check initialized a model")
    monkeypatch.setattr(train, "build_resnet3d", unexpected_model)
    train.main(arguments(root, output) + ["--check-data"])
    assert not output.exists()


@pytest.mark.parametrize("protocol", ["legacy", "whbus_v1"])
def test_interrupted_resume_matches_uninterrupted_training(tmp_path, monkeypatch, protocol):
    root = make_whbus(tmp_path / "WHBUS")
    monkeypatch.setattr(train, "build_resnet3d", tiny_resnet_replacement)
    full_output, resumed_output = tmp_path / "full", tmp_path / "resumed"
    extra = ["--protocol", "whbus_v1", "--warmup-epochs", "1", "--min-epochs", "0"] if protocol == "whbus_v1" else []
    train.main(arguments(root, full_output) + extra)
    normal_epoch = train.run_epoch
    training_calls = 0

    def interrupted_epoch(model, loader, device, optimizer=None, scaler=None, amp=True, **kwargs):
        nonlocal training_calls
        if optimizer is not None:
            training_calls += 1
            if training_calls == 2:
                raise KeyboardInterrupt
        return normal_epoch(model, loader, device, optimizer, scaler, amp, **kwargs)

    monkeypatch.setattr(train, "run_epoch", interrupted_epoch)
    with pytest.raises(SystemExit) as stopped:
        train.main(arguments(root, resumed_output) + extra)
    assert stopped.value.code == 130
    assert json.loads((resumed_output / "summary.json").read_text())["status"] == "interrupted"
    (resumed_output / "history.csv").write_text("uncommitted history\n", encoding="utf-8")
    monkeypatch.setattr(train, "run_epoch", normal_epoch)
    train.main(arguments(root, resumed_output) + extra + ["--resume"])
    full = torch.load(full_output / "last.pt", map_location="cpu", weights_only=False)
    resumed = torch.load(resumed_output / "last.pt", map_location="cpu", weights_only=False)
    assert resumed["epoch"] == 2
    assert all(torch.equal(tensor, resumed["model"][name]) for name, tensor in full["model"].items())
    with (resumed_output / "history.csv").open(newline="") as handle:
        assert [row["epoch"] for row in csv.DictReader(handle)] == ["1", "2"]
    assert json.loads((resumed_output / "summary.json").read_text())["status"] == "completed"
    with pytest.raises(SystemExit) as repeated:
        train.main(arguments(root, resumed_output) + extra)
    assert repeated.value.code == 1


@pytest.mark.parametrize("protocol", ["legacy", "whbus_v1"])
def test_real_r3d18_training_entrypoint_and_checkpoint(tmp_path, protocol):
    root = make_whbus(tmp_path / "WHBUS")
    with tempfile.TemporaryDirectory(prefix="buv-r3d-smoke-") as temporary:
        output = Path(temporary) / "run"
        extra = ["--protocol", "whbus_v1", "--warmup-epochs", "0", "--min-epochs", "0"] if protocol == "whbus_v1" else []
        train.main(arguments(root, output, epochs=1) + extra)
        summary = json.loads((output / "summary.json").read_text())
        assert summary["status"] == "completed" and summary["completed_epochs"] == 1
        best = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
        assert best["model"]["stem.0.weight"].shape == (64, 3, 3, 7, 7)
        assert best["model"]["fc.weight"].shape == (2, 512)
        assert (output / "last.pt").is_file() and (output / "val_predictions.csv").is_file()
        del best
        train.main(arguments(root, output, epochs=1) + extra + ["--resume"])


def test_auc_missing_for_single_class_validation():
    metrics = train.binary_metrics([0, 0], [[0.8, 0.2], [0.9, 0.1]], 0.1)
    assert metrics["auc"] is None and metrics["sensitivity"] is None
    assert metrics["accuracy"] == metrics["specificity"] == 1.0


def test_accuracy_checkpoint_uses_accuracy_then_macro_f1_then_auc(tmp_path, monkeypatch):
    root = make_whbus(tmp_path / "WHBUS")
    output = tmp_path / "accuracy"
    monkeypatch.setattr(train, "build_resnet3d", tiny_resnet_replacement)
    run_epoch = train.run_epoch
    validation_scores = iter([(0.60, 0.60, 0.99, 0.1), (0.75, 0.70, 0.85, 0.2),
                              (0.75, 0.71, 0.80, 0.3), (0.75, 0.71, 0.82, 0.4)])

    def controlled_epoch(model, loader, device, optimizer=None, scaler=None, amp=True, **kwargs):
        metrics, rows = run_epoch(model, loader, device, optimizer, scaler, amp, **kwargs)
        if optimizer is None:
            metrics.update(zip(("accuracy", "macro_f1", "auc", "loss"), next(validation_scores)))
        return metrics, rows

    monkeypatch.setattr(train, "run_epoch", controlled_epoch)
    train.main(arguments(root, output, epochs=4) + ["--selection-metric", "accuracy"])
    summary = json.loads((output / "summary.json").read_text())
    saved = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    assert saved["epoch"] == summary["best_epoch"] == 4
    assert saved["metrics"]["accuracy"] == 0.75 and saved["metrics"]["auc"] == 0.82
