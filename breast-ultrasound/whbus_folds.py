"""Fixed, video-stratified folds drawn solely from the official WHBUS training set."""

import json
from pathlib import Path
from random import Random

from backbone_specs import OFFICIAL_FINGERPRINTS
from dataset import BreastVideoDataset, CLASSES, split_audit_fields
from training_config import WHBUS_FOLD_PROTOCOL


FOLD_SEED = 42
FOLDS = (1, 2, 3)


def make_fold_manifest(audit):
    if audit["dataset"] != "whbus" or audit["fingerprint"] != OFFICIAL_FINGERPRINTS["whbus"]:
        raise ValueError("The folds require the audited WHBUS publisher split and complete frame lists.")

    train = audit["manifest"]["splits"]["train"]
    official_val = {row["sample_id"] for row in audit["manifest"]["splits"]["val"]}
    train_ids = {row["sample_id"] for row in train}
    if len(train_ids) != 147 or len(train) != 147 or len(official_val) != 37 or train_ids & official_val:
        raise ValueError("Expected 147 unique official training and 37 separate validation videos.")

    rng = Random(FOLD_SEED)
    by_class = []
    for target, expected_count in enumerate((81, 66)):
        ids = sorted(row["sample_id"] for row in train if row["target"] == target)
        if len(ids) != expected_count:
            raise ValueError("The official WHBUS training class counts differ.")
        rng.shuffle(ids)
        by_class.append(ids)

    folds = []
    for index in range(len(FOLDS)):
        validation_by_class = [ids[index::len(FOLDS)] for ids in by_class]
        folds.append({"fold": FOLDS[index],
                      "validation_ids": sorted(sid for ids in validation_by_class for sid in ids),
                      "validation_counts": dict(zip(CLASSES, map(len, validation_by_class)))})
    return {"schema_version": 1, "split_protocol": WHBUS_FOLD_PROTOCOL, "grouping": "video",
            "split_seed": FOLD_SEED, "source_fingerprint": audit["fingerprint"], "folds": folds}


def fold_records(official_records, plan, fold):
    if fold not in FOLDS:
        raise ValueError("Select WHBUS fold 1, 2 or 3.")
    validation_ids = set(plan["folds"][fold - 1]["validation_ids"])
    records = {"train": [], "val": []}
    for record in official_records:
        records["val" if record.sample_id in validation_ids else "train"].append(record)
    if len(records["val"]) != 49 or len(records["train"]) != 98:
        raise ValueError("Expected 98 training and 49 held-out videos inside the official WHBUS training set.")
    return records


def make_fold_datasets(official_training, audit, config):
    plan = json.loads(Path(config["fold_manifest"]).read_text(encoding="utf-8"))
    if plan != make_fold_manifest(audit):
        raise ValueError("The fold manifest does not match the fixed audited WHBUS partition.")
    records = fold_records(official_training.records, plan, config["fold"])

    def build(split):
        training = split == "train"
        return BreastVideoDataset(official_training.frames_root, records[split],
                                  config["num_frames"], config["image_size"], training, config["seed"],
                                  config["augmentation"] if training else None, config["normalization"])

    fold_audit = {**audit, **split_audit_fields("whbus", records),
                  "parent_official_fingerprint": audit["fingerprint"], "fold": config["fold"],
                  "split_seed": plan["split_seed"], "split_protocol": plan["split_protocol"]}
    return build("train"), build("val"), fold_audit
