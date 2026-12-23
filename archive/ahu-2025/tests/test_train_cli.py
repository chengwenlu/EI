"""Check training CLI configuration with the training routine replaced by a recorder."""

import copy
import sys

from ahu.common import load_config


def test_resume_uses_checkpoint_local_files_without_running_training(tmp_path, monkeypatch):
    import ahu.engine
    import train

    saved = load_config("configs/baseline.yaml")
    saved["data"]["manifest"] = "/old/server/manifest.json"
    saved["train"]["output"] = "/old/server/run"
    captured = {}

    def record(config, resume):
        captured.update(config=copy.deepcopy(config), resume=resume)

    checkpoint_path = tmp_path / "moved_run" / "last.pt"
    monkeypatch.setattr(ahu.engine, "load_checkpoint", lambda path: {"config": copy.deepcopy(saved)})
    monkeypatch.setattr(ahu.engine, "run_training", record)
    monkeypatch.setattr(sys, "argv", ["train.py", "--resume", str(checkpoint_path)])
    train.main()
    assert captured["config"]["data"]["manifest"] == str(checkpoint_path.parent / "manifest.json")
    assert captured["config"]["train"]["output"] == str(checkpoint_path.parent)
    assert captured["resume"] == str(checkpoint_path)


def test_seed_override_names_a_distinct_experiment(monkeypatch):
    import ahu.engine
    import train

    captured = {}
    monkeypatch.setattr(ahu.engine, "run_training", lambda config, resume: captured.update(config=config))
    monkeypatch.setattr(sys, "argv", ["train.py", "--pooling", "attention", "--seed", "7"])
    train.main()
    assert captured["config"]["train"]["output"] == "runs/attention_seed7"
    assert captured["config"]["train"]["seed"] == 7


def test_recipe_seed_override_keeps_output_distinct(monkeypatch):
    import ahu.engine
    import train

    captured = {}
    monkeypatch.setattr(ahu.engine, "run_training", lambda config, resume: captured.update(config=config))
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", "configs/attention_frozen.yaml", "--seed", "7"])
    train.main()
    assert captured["config"]["train"]["output"] == "runs/attention_frozen_seed7"


def test_v3_cli_preserves_density_and_uses_a_distinct_output(monkeypatch):
    import ahu.engine
    import train

    captured = {}
    monkeypatch.setattr(ahu.engine, "run_training", lambda config, resume: captured.update(config=config))
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", "configs/v3.yaml", "--seed", "43", "--no-pretrained"])
    train.main()
    assert captured["config"]["model"]["pooling"] == "maxsoft"
    assert captured["config"]["model"]["maxsoft_density"] == "visual_class"
    assert captured["config"]["train"]["output"] == "runs/maxsoft_visual_class_seed43"
