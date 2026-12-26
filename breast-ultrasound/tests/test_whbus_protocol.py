from collections import OrderedDict
import json

from PIL import Image
import pytest
import torch
from torch import nn

from dataset import load_datasets
import train
from training_config import LEGACY_DEFAULTS, training_defaults
from test_dataset import make_whbus
from test_training import arguments, tiny_resnet_replacement


def test_whbus_defaults_are_separate_from_miccai_and_legacy(capsys):
    _, _, whbus = train.parse_args(["--dataset", "whbus", "--device", "cpu"])
    _, _, historical = train.parse_args(["--dataset", "whbus", "--protocol", "whbus_v1", "--device", "cpu"])
    _, _, miccai = train.parse_args(["--dataset", "miccai-buv", "--device", "cpu"])
    assert (whbus["protocol"], whbus["backbone"], whbus["selection_metric"]) == (
        "whbus_final", "tsm_resnet50", "accuracy")
    assert (whbus["num_frames"], whbus["image_size"], whbus["batch_size"]) == (32, 224, 4)
    assert whbus["protocol_overrides"] == []
    assert "whbus_final" in whbus["output"] and "tsm_resnet50_seed42" in whbus["output"]
    assert (historical["num_frames"], historical["image_size"], historical["batch_size"]) == (32, 112, 8)
    assert historical["selection_metric"] == "auc" and "whbus_v1" in historical["output"]
    assert miccai["protocol"] == "legacy" and miccai["num_frames"] == 16 and miccai["batch_size"] == 4
    assert miccai["augmentation"] == LEGACY_DEFAULTS["augmentation"]
    assert miccai["weight_decay"] == 1e-4 and miccai["epochs"] == 50
    train.main(["--dataset", "whbus", "--device", "cpu", "--print-config"])
    assert json.loads(capsys.readouterr().out)["protocol"] == "whbus_final"
    with pytest.raises(SystemExit):
        train.parse_args(["--dataset", "miccai-buv", "--protocol", "whbus_v1"])


def test_grouped_optimizer_and_warmup_cosine_cover_every_parameter_once():
    model = nn.Sequential(OrderedDict([
        ("stem", nn.Conv3d(3, 4, 3)), ("bn", nn.BatchNorm3d(4)),
        ("pool", nn.AdaptiveAvgPool3d(1)), ("flatten", nn.Flatten()), ("fc", nn.Linear(4, 2))]))
    config = training_defaults("whbus")
    optimizer = train.create_optimizer(model, config)
    actual = [id(p) for group in optimizer.param_groups for p in group["params"]]
    assert len(actual) == len(set(actual)) == len(list(model.parameters()))
    for group in optimizer.param_groups:
        assert group["lr"] == pytest.approx(1e-4 if group["name"].startswith("head") else 1e-5)
        for p in group["params"]:
            assert group["weight_decay"] == (0.01 if p.ndim > 1 else 0.0)
    scheduler = train.create_scheduler(optimizer, config)
    rates = []
    for _ in range(60):
        rates.append([group["lr"] for group in optimizer.param_groups])
        optimizer.step()
        scheduler.step()
    for index, group in enumerate(optimizer.param_groups):
        base = 1e-4 if group["name"].startswith("head") else 1e-5
        assert rates[0][index] == pytest.approx(base * 0.1)
        assert rates[4][index] == pytest.approx(base)
        assert rates[-1][index] == pytest.approx(base * 0.01)


def test_clip_augmentation_is_shared_by_frames_and_validation_stays_fixed(tmp_path):
    root = make_whbus(tmp_path / "WHBUS")
    # Nonuniform, identical frames reveal accidental frame-dependent geometric transforms.
    for path in root.rglob("*.png"):
        image = Image.new("L", (12, 10))
        image.putdata([(x * 17 + y * 11) % 256 for y in range(10) for x in range(12)])
        image.save(path)
    aug = training_defaults("whbus")["augmentation"]
    training, val, _ = load_datasets("whbus", root, num_frames=5, image_size=16, augmentation=aug)
    reference = val[0]["video"].clone()
    first = training[0]["video"]
    assert torch.equal(first[:, 0], first[:, 1])
    assert torch.equal(first, training[0]["video"])
    training.set_epoch(2)
    assert not torch.equal(first, training[0]["video"])
    val.set_epoch(2)
    assert torch.equal(reference, val[0]["video"])


def test_early_stop_survives_resume_and_completed_resume_is_idempotent(tmp_path, monkeypatch):
    root = make_whbus(tmp_path / "WHBUS")
    output = tmp_path / "early"
    monkeypatch.setattr(train, "build_resnet3d", tiny_resnet_replacement)
    normal_epoch = train.run_epoch
    training_calls = 0

    def controlled_epoch(model, loader, device, optimizer=None, scaler=None, amp=True, **kwargs):
        nonlocal training_calls
        if optimizer is not None:
            training_calls += 1
            if training_calls == 3:
                raise KeyboardInterrupt
        metrics, rows = normal_epoch(model, loader, device, optimizer, scaler, amp, **kwargs)
        if optimizer is None:
            metrics["auc"] = 0.75
        return metrics, rows

    extra = ["--protocol", "whbus_v1", "--warmup-epochs", "2", "--min-epochs", "3",
             "--early-stopping-patience", "2"]
    monkeypatch.setattr(train, "run_epoch", controlled_epoch)
    with pytest.raises(SystemExit) as stopped:
        train.main(arguments(root, output, epochs=6) + extra)
    assert stopped.value.code == 130
    # Resume resolves the saved budget and all WHBUS regularization settings automatically.
    resume_args = ["--dataset", "whbus", "--output", str(output), "--device", "cpu", "--resume"]
    train.main(resume_args)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["completed_epochs"] == 3 and summary["planned_epochs"] == 6
    assert summary["stopped_early"] and summary["stop_reason"] == "early_stopping"

    def unexpected_epoch(*args, **kwargs):
        raise AssertionError("A completed early-stopped run resumed training")

    monkeypatch.setattr(train, "run_epoch", unexpected_epoch)
    train.main(resume_args)
    assert json.loads((output / "summary.json").read_text())["completed_epochs"] == 3
    with pytest.raises(SystemExit) as changed:
        train.main(resume_args + ["--label-smoothing", "0.2"])
    assert changed.value.code == 1


def test_historical_checkpoint_without_protocol_keeps_legacy_settings(tmp_path, monkeypatch):
    root = make_whbus(tmp_path / "WHBUS")
    output = tmp_path / "historical"
    monkeypatch.setattr(train, "build_resnet3d", tiny_resnet_replacement)
    train.main(arguments(root, output, epochs=1))
    checkpoint = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
    original_keys = {"dataset", "data_root", "frames_root", "output", "num_frames", "image_size", "batch_size",
                     "epochs", "num_workers", "seed", "learning_rate", "weight_decay", "weights", "weights_path",
                     "device", "selection_metric", "amp"}
    legacy = {key: value for key, value in checkpoint["config"].items() if key in original_keys}
    checkpoint["config"] = legacy
    checkpoint["format_version"] = 1
    checkpoint.pop("early_stopping")
    torch.save(checkpoint, output / "last.pt")
    (output / "config.json").write_text(json.dumps(legacy), encoding="utf-8")
    train.main(["--dataset", "whbus", "--output", str(output), "--device", "cpu", "--resume"])
    saved = json.loads((output / "config.json").read_text())
    assert saved["protocol"] == "legacy" and saved["dropout"] == 0 and saved["augmentation"] == LEGACY_DEFAULTS["augmentation"]
