"""Validate the V3 queue with recorded subprocesses and synthetic files."""

import copy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ahu.common import PROJECT_ROOT, digest, load_config, write_json
from ahu.metadata import manifest_fingerprint
import run_ahu_v3 as suite


def test_matrix_recipe_and_dry_run_are_training_free(tmp_path):
    assert len(suite.training_jobs("all")) == 30
    assert suite.training_jobs("all")[:10] == suite.training_jobs("pilot")
    assert len(set(suite.training_jobs("all"))) == 30
    recipe = suite.make_recipe(None, tmp_path / "manifest.json")
    assert recipe["train"]["epochs"] == 50 and recipe["train"]["selection_metric"] == "top1"
    assert recipe["model"]["maxsoft_beta"] == recipe["model"]["maxsoft_strength"] == 1
    output = tmp_path / "never_created"
    result = subprocess.run([sys.executable, "run_ahu_v3.py", "--dry-run", "--output", str(output)],
                            cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "30 training runs" in result.stdout and "30 mambaout_tiny / seed44 / v3" in result.stdout
    assert not output.exists()


def test_v3_queue_preserves_variants_seeds_resume_and_summary(tiny_manifest, tiny_data, tmp_path, monkeypatch):
    manifest = copy.deepcopy(tiny_manifest)
    manifest["split_protocol"].update(grouping="decoded_exact_frame_connected_components", cross_split_duplicate_hashes=0)
    chosen = next(row for row in manifest["samples"] if row["sample_id"] in manifest["splits"]["val"])
    chosen["frames"] = [f"{chosen['folder']}/{i}.jpg" for i in range(16)]
    manifest["fingerprint"] = manifest_fingerprint(manifest)
    manifest_path, pairs_path = tmp_path / "manifest.json", tmp_path / "pairs.json"
    write_json(manifest_path, manifest)
    pairs = {"manifest_fingerprint": manifest["fingerprint"], "split": "val", "num_frames": 8,
             "seed": 42, "threshold": 0.90, "candidate_draws_per_sample": 32,
             "pairs": [{"sample_id": chosen["sample_id"],
                        "low": {"indices": list(range(0, 16, 2)), "max_pair_ssim": 0.5},
                        "high": {"indices": list(range(1, 16, 2)), "max_pair_ssim": 0.95}}]}
    pairs["fingerprint"] = digest(pairs)
    write_json(pairs_path, pairs)
    output = tmp_path / "v3"
    args = SimpleNamespace(manifest=str(manifest_path), natural_pairs=str(pairs_path), weights_dir=None,
                           stage="pilot", resume=False, device="cpu")
    recipe = suite.make_recipe(str(tiny_data), output / "manifest.json")
    calls = []

    def value(command, name):
        return command[command.index(name) + 1]

    def fake_process(command, log, **kwargs):
        if command[0] == "train.py":
            resumed = "--resume" in command
            if resumed:
                directory = Path(value(command, "--resume")).parent
                config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            else:
                config = load_config(value(command, "--config"))
                directory = Path(config["train"]["output"])
                directory.mkdir()
                write_json(directory / "config.json", config)
                write_json(directory / "manifest.json", manifest)
                (directory / "last.pt").touch()
            job = config["model"]["backbone"], config["train"]["seed"], directory.parent.name
            assert all(config["model"][key] == setting for key, setting in suite.VARIANTS[job[2]].items())
            calls.append((job, resumed))
            if job == ("resnet18", 42, "maxsoft") and not resumed:
                raise RuntimeError("Synthetic process failure")
            for file in ("best.pt", "metrics.json", "predictions.csv"):
                (directory / file).touch()
            write_json(directory / "training_summary.json", {"status": "completed"})
            return
        protocol = command[1]
        directory = Path(value(command, "--output"))
        directory.mkdir()
        seed = int(directory.parent.parent.name[4:])
        backbone = directory.parent.parent.parent.name
        calls.append(protocol)
        models = []
        for i, (variant, setting) in enumerate(suite.VARIANTS.items()):
            assert f"/{variant}/" in command[command.index("--checkpoint") + 1 + i * 2].replace("\\", "/")
            metric = {"top1": 0.4 + 0.01 * (seed - 42) + i * 0.02, "top3": 0.7,
                      "macro_f1": 0.2, "prediction_flip_rate": i * 0.01, "correct_to_wrong_rate": 0.1}
            conditions = [{"extra_copies": k, **metric} for k in (0, 1, 2, 4, 8)]
            if protocol == "natural":
                assert value(command, "--pairs") == str(output / "natural_frame_pairs.json")
                conditions = {"low": metric, "high": metric}
            models.append({**setting, "conditions": conditions, "backbone": backbone, "num_samples": 4,
                           "prediction_flip_rate": metric["prediction_flip_rate"], "correct_to_wrong_rate": 0.1})
        (directory / "prediction_changes.png").touch()
        write_json(directory / "summary.json", {"manifest_fingerprint": manifest["fingerprint"], "models": models})

    monkeypatch.setattr(suite, "_invoke", fake_process)
    with pytest.raises(RuntimeError, match="Synthetic process failure"):
        suite.run_suite(args, output, recipe)
    assert len(calls) == 3
    args.resume = True
    suite.run_suite(args, output, recipe)
    assert calls[3][0] == ("resnet18", 42, "maxsoft") and calls[3][1] is True
    assert len([row for row in calls if isinstance(row, tuple)]) == 11
    partial = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert all(row["top1"]["n"] == 1 and row["top1"]["std"] is None for row in partial["aggregate"])
    args.stage = "all"
    suite.run_suite(args, output, recipe)
    assert len([row for row in calls if isinstance(row, tuple)]) == 31
    complete = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for row in complete["aggregate"]:
        assert row["seeds"] == [42, 43, 44]
        assert row["top1"]["std"] == pytest.approx(0.01)
    target = next(row for row in complete["paired_differences"] if row["backbone"] == "resnet18"
                  and row["reference"] == "attention" and row["candidate"] == "v3"
                  and row["protocol"] == "predictions" and row["condition"] == "0")
    assert target["num_seeds"] == 3 and target["top1"]["mean"] == pytest.approx(8)
    previous = len(calls)
    suite.run_suite(args, output, recipe)
    assert len(calls) == previous
    changed = copy.deepcopy(recipe)
    changed["model"]["maxsoft_beta"] = 2
    with pytest.raises(ValueError, match="fingerprints differ"):
        suite.run_suite(args, output, changed)
    assert len(calls) == previous
