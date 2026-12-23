"""Group the source manifest and exercise the launcher without real training."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import run_ahu_experiments as suite
from ahu.common import load_config, write_json
from ahu.metadata import load_manifest, make_grouped_manifest, manifest_fingerprint


@pytest.fixture
def grouped_source(tiny_manifest, tmp_path):
    source = copy.deepcopy(tiny_manifest)
    for index, sample in enumerate(source["samples"]):
        target = index % 2
        label = source["classes"][target]
        sample.update(target=target, labels=[label], folder=f"{sample['sample_id']}_{label}")
        sample["frames"] = [f"{sample['folder']}/{Path(frame).name}" for frame in sample["frames"]]
    source["fingerprint"] = manifest_fingerprint(source)
    ids = [sample["sample_id"] for sample in source["samples"]]
    report_path = tmp_path / "duplicate_report"
    duplicates = [{"decoded_sha256": f"{index:064x}", "sample_ids": peers}
                  for index, peers in enumerate((ids[:2], ids[1:3], ids[3:5]))]
    write_json(report_path / "cross_sample_duplicates.json", duplicates)
    write_json(report_path / "summary.json", {
        "manifest_fingerprint": source["fingerprint"], "split": "all", "limit_samples": None,
        "num_samples": len(ids), "num_frames": sum(len(row["frames"]) for row in source["samples"]),
        "cross_sample_duplicate_hashes": len(duplicates),
    })
    return source, report_path, ids


def test_grouped_split_preserves_transitive_groups_and_reuses_schema(grouped_source, tmp_path):
    source, report, ids = grouped_source
    grouped = make_grouped_manifest(source, report)
    assert grouped == make_grouped_manifest(source, report)
    assert source["fingerprint"] != grouped["fingerprint"]
    val = set(grouped["splits"]["val"])
    assert len(val & set(ids[:3])) in (0, 3)
    assert len(val & set(ids[3:5])) in (0, 2)
    assert grouped["split_protocol"]["cross_split_duplicate_hashes"] == 0
    path = tmp_path / "grouped.json"
    write_json(path, grouped)
    assert load_manifest(path) == grouped
    summary_path = report / "summary.json"
    write_json(summary_path, {**json.loads(summary_path.read_text(encoding="utf-8")), "limit_samples": 1})
    with pytest.raises(ValueError, match="every valid frame"):
        make_grouped_manifest(source, report)


def test_matrix_sizes_and_recipe_are_fixed(tmp_path):
    assert len(suite.training_jobs("all")) == 18
    assert suite.training_jobs("all")[:6] == suite.training_jobs("pilot")
    assert len(suite.training_jobs("extend-v2")) == 6
    recipe = suite.recipe_for(None, tmp_path / "manifest.json")
    assert recipe["train"]["epochs"] == 50 and recipe["train"]["seed"] == 42
    assert recipe["train"]["selection_metric"] == "top1" and recipe["train"]["encoder_policy"] == "full"


def test_suite_stops_and_resumes_serially_on_same_manifest(grouped_source, tiny_data, tmp_path, monkeypatch):
    source, report, _ = grouped_source
    manifest = make_grouped_manifest(source, report)
    manifest_file = tmp_path / "grouped.json"
    write_json(manifest_file, manifest)
    output = tmp_path / "experiment"
    args = SimpleNamespace(manifest=str(manifest_file), stage="pilot", weights_dir=None, resume=False, device="cpu")
    recipe = suite.recipe_for(str(tiny_data), output / "manifest.json")
    jobs = suite.training_jobs("pilot")
    calls = []

    def value(command, option):
        return command[command.index(option) + 1]

    def fake_process(command, log, *, lock_fds=()):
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
            name = config["model"]["backbone"], config["model"]["pooling"]
            calls.append((name, resumed))
            if name == jobs[1] and not resumed:
                raise RuntimeError("Interrupted after saving last.pt")
            for file in ("best.pt", "metrics.json", "predictions.csv"):
                (directory / file).touch()
            write_json(directory / "training_summary.json", {"status": "completed"})
        else:
            calls.append(command[1])
            directory = Path(value(command, "--output"))
            directory.mkdir()
            (directory / "prediction_changes.png").touch()
            write_json(directory / "summary.json", {"manifest_fingerprint": manifest["fingerprint"], "models": []})

    monkeypatch.setattr(suite, "_invoke", fake_process)
    with pytest.raises(RuntimeError, match="after saving"):
        suite._run_suite(args, output, recipe, jobs)
    assert calls == [(jobs[0], False), (jobs[1], False)]
    args.resume = True
    suite._run_suite(args, output, recipe, jobs)
    assert calls[2:] == [(jobs[1], True), (jobs[2], False), "predictions", "natural",
                         (jobs[3], False), (jobs[4], False), (jobs[5], False), "predictions", "natural"]
    finished_calls = list(calls)
    suite._run_suite(args, output, recipe, jobs)
    assert calls == finished_calls
    assert (output / "results.csv").is_file()

    args.stage = "extend-v2"
    with pytest.raises(ValueError, match="18 initial"):
        suite._run_suite(args, output, recipe, suite.training_jobs(args.stage))
    assert calls == finished_calls
    monkeypatch.setattr(suite.importlib.util, "find_spec", lambda name: True)
    args.stage = "all"
    suite._run_suite(args, output, recipe, suite.training_jobs(args.stage))
    trained = [call for call in calls if isinstance(call, tuple) and call != (jobs[1], False)]
    assert [name for name, resumed in trained] == suite.training_jobs("all")
    completed = len(calls)
    args.stage = "extend-v2"
    suite._run_suite(args, output, recipe, suite.training_jobs(args.stage))
    assert [call[0] for call in calls[completed:] if isinstance(call, tuple)] == suite.training_jobs("extend-v2")

    modified = copy.deepcopy(recipe)
    modified["train"]["batch_size"] = 4
    with pytest.raises(ValueError, match="experiment settings"):
        suite._run_suite(args, output, modified, jobs)
