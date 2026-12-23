"""Training-policy regressions using synthetic inputs and disabled optimizer updates."""

import copy
import csv
import json

import pytest
import torch
from torch import nn

from ahu.common import load_config, validate_training_config, write_json
from ahu.dataset import AHUDataset
from ahu.engine import create_optimizer_and_scheduler, make_loader, set_training_phase
from ahu.models import FrameClassifier


class SmallEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4), nn.ReLU())
        self.layer4 = nn.Sequential(nn.Conv2d(4, 4, 1), nn.BatchNorm2d(4), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, images):
        return self.pool(self.layer4(self.stem(images))).flatten(1)


def small_model(config=None, initialize_encoder=False):
    dropout = config["model"].get("dropout", 0.0) if config else 0.2
    return FrameClassifier(encoder=SmallEncoder(), feature_dim=4, pretrained=False,
                           pooling="attention", attention_hidden=4, dropout=dropout)


@pytest.mark.parametrize("filename", ["attention_frozen.yaml", "attention_finetune.yaml"])
def test_optimized_configs(filename):
    config = load_config("configs/" + filename)
    assert config["train"]["selection_metric"] == "top1"
    assert config["train"]["early_stopping_patience"] == 8
    assert config["train"]["epochs"] == 30
    assert config["data"]["augmentation"]["enabled"]
    assert config["model"]["dropout"] == 0.2


def test_augmentation_is_bag_consistent_reproducible_and_training_only(tiny_manifest, tiny_data):
    settings = {"enabled": True, "rotation_degrees": 5.0, "brightness": 0.1, "contrast": 0.1}
    dataset = AHUDataset(tiny_manifest, tiny_data, "all", image_size=16, training=True, augmentation=settings)
    first = dataset[0]
    torch.testing.assert_close(first["frames"][0], first["frames"][1], rtol=0, atol=0)
    torch.testing.assert_close(first["frames"], dataset[0]["frames"], rtol=0, atol=0)
    assert (first["frames"][~first["mask"]] == 0).all()
    plain = AHUDataset(tiny_manifest, tiny_data, "all", image_size=16, training=True)
    assert first["frame_paths"] == plain[0]["frame_paths"]
    dataset.set_epoch(1)
    assert not torch.equal(first["frames"], dataset[0]["frames"])
    validation = AHUDataset(tiny_manifest, tiny_data, "all", image_size=16, training=False, augmentation=settings)
    clean = AHUDataset(tiny_manifest, tiny_data, "all", image_size=16, training=False)
    torch.testing.assert_close(validation[0]["frames"], clean[0]["frames"], rtol=0, atol=0)


def test_real_loaders_receive_augmentation_settings(tiny_manifest, tiny_data):
    config = load_config("configs/attention_frozen.yaml")
    config["data"].update(root=str(tiny_data), num_workers=0, image_size=16)
    training, _ = make_loader(config, tiny_manifest, "train", torch.device("cpu"), training=True)
    validation, _ = make_loader(config, tiny_manifest, "val", torch.device("cpu"))
    assert training.training and training.augmentation["enabled"]
    assert not validation.training
    clean = AHUDataset(tiny_manifest, tiny_data, "val", image_size=16)
    torch.testing.assert_close(validation[0]["frames"], clean[0]["frames"], rtol=0, atol=0)


def test_warmup_then_layer4_gradients_and_frozen_batch_norm_without_updates():
    config = load_config("configs/attention_finetune.yaml")
    model = small_model(config)
    frames = torch.rand(2, 2, 3, 8, 8)
    mask = torch.ones(2, 2, dtype=torch.bool)
    buffers = {key: value.clone() for key, value in model.encoder.named_buffers()}
    for epoch, phase in ((0, "head_warmup"), (3, "layer4_finetune")):
        model.zero_grad(set_to_none=True)
        model.train()  # The policy must undo this for frozen modules every epoch.
        assert set_training_phase(model, config["train"], epoch) == phase
        assert not model.encoder.stem.training
        assert model.head.training and model.dropout.training
        assert all(not module.training for module in model.modules() if isinstance(module, nn.BatchNorm2d))
        model(frames, mask)["logits"].sum().backward()
        assert all(parameter.grad is None for parameter in model.encoder.stem.parameters())
        assert all((parameter.grad is not None) == (epoch >= 3) for parameter in model.encoder.layer4.parameters())
        assert all(parameter.grad is not None for parameter in model.head.parameters())
        for key, value in model.encoder.named_buffers():
            torch.testing.assert_close(value, buffers[key], rtol=0, atol=0)


def test_frozen_encoder_and_legacy_full_policy():
    model = small_model()
    settings = load_config("configs/attention_frozen.yaml")["train"]
    assert set_training_phase(model, settings, 10) == "frozen_encoder"
    assert not model.encoder.training
    assert all(not parameter.requires_grad for parameter in model.encoder.parameters())
    legacy = load_config("configs/baseline.yaml")["train"]
    assert set_training_phase(model, legacy, 0) == "full_finetune"
    assert all(parameter.requires_grad for parameter in model.encoder.parameters())
    assert all(module.training for module in model.modules() if isinstance(module, nn.BatchNorm2d))
    optimizer, scheduler = create_optimizer_and_scheduler(model, legacy)
    assert len(optimizer.param_groups) == 1
    assert isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)


def test_group_learning_rates_transition_and_resume_without_updates(monkeypatch):
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda self, closure=None: None)
    settings = load_config("configs/attention_finetune.yaml")["train"]
    optimizer, scheduler = create_optimizer_and_scheduler(small_model(), settings)
    rates = []
    for epoch in range(5):
        rates.append([group["lr"] for group in optimizer.param_groups])
        optimizer.step()  # Disabled above, only marks the scheduler call order.
        scheduler.step()
    assert rates[:3] == [[0.0003, 0.0]] * 3
    assert rates[3] == [0.0001, 0.00001]
    assert 0 < rates[4][0] < rates[3][0]
    restored_optimizer, restored_scheduler = create_optimizer_and_scheduler(small_model(), settings)
    restored_optimizer.load_state_dict(optimizer.state_dict())
    restored_scheduler.load_state_dict(scheduler.state_dict())
    for _ in range(3):
        optimizer.step()
        restored_optimizer.step()
        scheduler.step()
        restored_scheduler.step()
        assert [group["lr"] for group in restored_optimizer.param_groups] == [group["lr"] for group in optimizer.param_groups]


@pytest.mark.parametrize("pooling", ["mean", "attention", "redundancy_attention"])
@torch.inference_mode()
def test_dropout_eval_and_old_state_dicts(pooling):
    legacy = FrameClassifier(encoder=nn.Identity(), feature_dim=4, pretrained=False, pooling=pooling)
    regularized = FrameClassifier(encoder=nn.Identity(), feature_dim=4, pretrained=False, pooling=pooling, dropout=0.2)
    regularized.load_state_dict(legacy.state_dict(), strict=True)
    features, mask = torch.randn(2, 3, 4), torch.ones(2, 3, dtype=torch.bool)
    legacy.eval()
    regularized.eval()
    torch.testing.assert_close(legacy.classify_features(features, mask)["logits"], regularized.classify_features(features, mask)["logits"])
    assert isinstance(regularized.head, nn.Linear)


def setup_mock_training(monkeypatch, tiny_manifest, tiny_data, tmp_path):
    import ahu.engine as engine

    config = load_config("configs/attention_finetune.yaml")
    config["train"].update(epochs=6, warmup_epochs=3, device="cpu", amp=False, output=str(tmp_path / "run"), early_stopping_patience=0)
    config["data"].update(root=str(tiny_data), manifest=str(tmp_path / "manifest.json"), num_workers=0)
    write_json(config["data"]["manifest"], tiny_manifest)

    class Samples:
        def set_epoch(self, epoch):
            self.epoch = epoch

    batch = {"frames": torch.ones(2, 2, 3, 8, 8), "mask": torch.ones(2, 2, dtype=torch.bool), "targets": torch.tensor([0, 1])}
    monkeypatch.setattr(engine, "make_loader", lambda *args, **kwargs: (Samples(), [batch]))
    monkeypatch.setattr(engine, "build_model", small_model)
    # Backward remains real. This test never changes any parameter values.
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda self, closure=None: None)
    monkeypatch.setattr(engine, "save_evaluation", lambda output, metrics, *args: write_json(output / "metrics.json", metrics))
    return config


def fake_inference(values):
    sequence = iter(values)

    def infer(*args, **kwargs):
        top1, top3, macro_f1, loss = next(sequence)
        return {"top1": top1, "top3": top3, "top5": 0.9, "macro_f1": macro_f1, "loss": loss}, [], [], []

    return infer


def test_selection_early_stop_and_independent_checkpoints(tiny_manifest, tiny_data, tmp_path, monkeypatch):
    import ahu.engine as engine

    config = setup_mock_training(monkeypatch, tiny_manifest, tiny_data, tmp_path)
    config["train"]["early_stopping_patience"] = 2
    values = [(0.4, 0.7, 0.2, 2.0), (0.4, 0.75, 0.3, 1.8), (0.41, 0.72, 0.25, 1.7),
              (0.41, 0.7, 0.26, 1.9), (0.41, 0.7, 0.3, 2.0)]
    monkeypatch.setattr(engine, "infer", fake_inference(values))
    engine.run_training(config)
    output = tmp_path / "run"
    last = engine.load_checkpoint(output / "last.pt")
    assert last["epoch"] == 4
    assert last["early_stopping_bad_epochs"] == 2
    assert engine.load_checkpoint(output / "best_top1.pt")["epoch"] == 4
    assert engine.load_checkpoint(output / "best_top3.pt")["epoch"] == 1
    assert engine.load_checkpoint(output / "best.pt")["epoch"] == 4
    assert json.loads((output / "metrics.json").read_text())["top1"] == 0.41
    assert json.loads((output / "training_summary.json").read_text())["status"] == "early_stopped"
    with pytest.raises(ValueError, match="early-stopping"):
        engine.run_training(config, str(output / "last.pt"))


def test_interrupted_resume_preserves_phases_rates_rng_and_parameters(tiny_manifest, tiny_data, tmp_path, monkeypatch):
    import ahu.engine as engine

    config = setup_mock_training(monkeypatch, tiny_manifest, tiny_data, tmp_path)
    values = [(0.4 + index * 0.01, 0.7, 0.2, 2.0) for index in range(6)]
    monkeypatch.setattr(engine, "infer", fake_inference(values))
    engine.run_training(config)
    complete = engine.load_checkpoint(tmp_path / "run" / "last.pt")
    config["train"]["output"] = str(tmp_path / "resumed")
    infer = fake_inference(values)
    calls = []

    def interrupt(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("Simulated interruption")
        return infer(*args, **kwargs)

    monkeypatch.setattr(engine, "infer", interrupt)
    with pytest.raises(RuntimeError, match="Simulated interruption"):
        engine.run_training(config)
    history_path = tmp_path / "resumed" / "history.csv"
    with history_path.open(newline="") as handle:
        abandoned = list(csv.DictReader(handle))[-1]
    with history_path.open("a", newline="") as handle:
        csv.DictWriter(handle, fieldnames=list(abandoned)).writerow({**abandoned, "epoch": 3})
    monkeypatch.setattr(engine, "infer", fake_inference(values[2:]))
    engine.run_training(config, str(tmp_path / "resumed" / "last.pt"))
    resumed = engine.load_checkpoint(tmp_path / "resumed" / "last.pt")
    assert resumed["best_epochs"] == complete["best_epochs"]
    assert resumed["scheduler"] == complete["scheduler"]
    assert resumed["optimizer"] == complete["optimizer"]
    torch.testing.assert_close(resumed["rng"]["torch"], complete["rng"]["torch"], rtol=0, atol=0)
    for key, value in complete["model"].items():
        torch.testing.assert_close(resumed["model"][key], value, rtol=0, atol=0)
    with (tmp_path / "resumed" / "history.csv").open(newline="") as handle:
        history = list(csv.DictReader(handle))
    assert [row["phase"] for row in history] == ["head_warmup"] * 3 + ["layer4_finetune"] * 3
    assert history[3]["encoder_learning_rate"] == "1e-05"


def test_final_checkpoint_recovers_summary_without_new_epochs(tiny_manifest, tiny_data, tmp_path, monkeypatch):
    import ahu.engine as engine

    config = setup_mock_training(monkeypatch, tiny_manifest, tiny_data, tmp_path)
    config["train"].update(encoder_policy="full", warmup_epochs=0, epochs=1)
    config["train"]["early_stopping_patience"] = 0
    monkeypatch.setattr(engine, "infer", fake_inference([(0.4, 0.7, 0.2, 2.0)]))
    engine.run_training(config)
    output = tmp_path / "run"
    (output / "predictions.csv").touch()  # The tiny fixture mocks validation artifact rendering.
    (output / "training_summary.json").unlink()
    engine.run_training(config, str(output / "last.pt"))
    summary = json.loads((output / "training_summary.json").read_text())
    assert summary["status"] == "completed" and summary["epoch"] == 1
    with pytest.raises(ValueError, match="already completed"):
        engine.run_training(config, str(output / "last.pt"))


def test_old_checkpoint_resumes_with_single_optimizer_group_and_top3_selection(tiny_manifest, tiny_data, tmp_path, monkeypatch):
    import ahu.engine as engine

    config = setup_mock_training(monkeypatch, tiny_manifest, tiny_data, tmp_path)
    for key in ("encoder_policy", "warmup_epochs", "freeze_batch_norm", "warmup_learning_rate",
                "encoder_learning_rate", "selection_metric", "early_stopping_patience"):
        config["train"].pop(key, None)
    config["model"].pop("dropout")
    config["data"].pop("augmentation")
    config["train"]["epochs"] = 4
    values = [(0.4, 0.76, 0.3, 2.0), (0.6, 0.7, 0.4, 1.9)]
    infer = fake_inference(values)
    calls = []

    def interrupt(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("Simulated interruption")
        return infer(*args, **kwargs)

    monkeypatch.setattr(engine, "infer", interrupt)
    with pytest.raises(RuntimeError, match="Simulated interruption"):
        engine.run_training(config)
    path = tmp_path / "run" / "last.pt"
    saved = engine.load_checkpoint(path)
    for key in ("best_scores", "best_epochs", "early_stopping_bad_epochs"):
        saved.pop(key)
    torch.save(saved, path)
    monkeypatch.setattr(engine, "infer", fake_inference([(0.5, 0.71, 0.3, 2.0)] * 2))
    engine.run_training(config, str(path))
    resumed = engine.load_checkpoint(path)
    assert resumed["epoch"] == 3
    assert len(resumed["optimizer"]["param_groups"]) == 1
    assert resumed["best_score"][0] == 0.76
    assert engine.load_checkpoint(tmp_path / "run" / "best.pt")["epoch"] == 0


@pytest.mark.parametrize("section,key,value", [
    ("model", "dropout", 1.0), ("model", "dropout", float("nan")),
    ("train", "encoder_policy", "unknown"), ("train", "selection_metric", "accuracy"),
    ("train", "learning_rate", -1), ("train", "encoder_learning_rate", 0),
    ("train", "early_stopping_patience", -1), ("train", "warmup_epochs", 30),
    ("train", "freeze_batch_norm", "true"),
    ("data", "augmentation", {"enabled": True, "contrast": 2}),
])
def test_invalid_training_controls(section, key, value):
    config = copy.deepcopy(load_config("configs/attention_finetune.yaml"))
    config[section][key] = value
    with pytest.raises(ValueError):
        validate_training_config(config)
