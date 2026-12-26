import json

import pytest

from dataset import BreastVideoDataset, VideoRecord, split_audit_fields
from run_whbus_input_cv import INPUTS, make_jobs, training_args
from train import parse_args
from training_config import WHBUS_INPUT_PROTOCOL, training_defaults
from whbus_folds import FOLDS, OFFICIAL_FINGERPRINTS, make_fold_datasets, make_fold_manifest


def test_folds_partition_only_official_training_videos(tmp_path, monkeypatch):
    def make_records(counts, prefix):
        return [VideoRecord(f"{prefix}/{target}/{index}", target, ("frame.png",))
                for target, count in enumerate(counts) for index in range(count)]

    official_train = make_records((81, 66), "train")
    official_val = make_records((20, 17), "val")
    audit = dict(dataset="whbus", **split_audit_fields("whbus", {"train": official_train, "val": official_val}))
    monkeypatch.setitem(OFFICIAL_FINGERPRINTS, "whbus", audit["fingerprint"])
    manifest = make_fold_manifest(audit)
    assert manifest == make_fold_manifest(audit)

    fold_path = tmp_path / "folds.json"
    fold_path.write_text(json.dumps(manifest), encoding="utf-8")
    source = BreastVideoDataset(tmp_path, official_train)
    used, fingerprints = set(), set()
    for fold in FOLDS:
        config = training_defaults("whbus", WHBUS_INPUT_PROTOCOL)
        config.update(fold=fold, fold_manifest=str(fold_path))
        fit, holdout, fold_audit = make_fold_datasets(source, audit, config)
        ids = {r.sample_id for r in holdout.records}
        assert len(fit) == 98 and len(ids) == 49 and not ids & used
        assert not ids & {r.sample_id for r in fit.records}
        assert fit.training and not holdout.training
        assert fold_audit["class_counts"]["val"] == {"benign": 27, "malignant": 22}
        assert fold_audit["class_counts"]["train"] == {"benign": 54, "malignant": 44}
        used |= ids
        fingerprints.add(fold_audit["fingerprint"])
    assert used == {r.sample_id for r in official_train} and len(fingerprints) == 3

    manifest["folds"][0]["validation_ids"][0] = official_val[0].sample_id
    fold_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        make_fold_datasets(source, audit, config)


def test_whbus_input_plan_has_twelve_distinct_accuracy_runs(tmp_path):
    jobs = make_jobs(tmp_path)
    expected = {(frames, size, fold) for frames, size in INPUTS for fold in FOLDS}
    assert len(jobs) == len({job["output"] for job in jobs}) == len(expected) == 12
    assert {(job["num_frames"], job["image_size"], job["fold"]) for job in jobs} == expected
    for job in jobs:
        argv = training_args(tmp_path, job, tmp_path / "folds.json", tmp_path / "tsm.pth")
        _, _, config = parse_args(argv + ["--device", "cpu"])
        assert config["protocol"] == WHBUS_INPUT_PROTOCOL and config["selection_metric"] == "accuracy"
        assert config["fold"] == job["fold"] and config["batch_size"] == 4 and config["seed"] == 42
