"""Paired AHU evaluation on real frame sets with a fixed temporal budget."""

from __future__ import annotations

import copy
from itertools import combinations
import json
from pathlib import Path
import random

import torch
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity
from tqdm import tqdm

from .common import digest, project_path, stable_seed, write_json
from .engine import infer, load_checkpoint, make_loader, model_from_checkpoint, resolve_device, validate_checkpoint_manifest
from .metadata import frame_path, load_manifest, records_for_split, sample_indices
from .metrics import correct_to_wrong, save_evaluation
from .redundancy import ssim_thumbnail
from .runtime import stage


FRAME_COUNT = 8
PAIR_SEED = 42
SIMILARITY_THRESHOLD = 0.90
MAX_DRAWS = 32


def _score_candidates(root: Path, paths: list[str], rng: random.Random):
    candidates = {tuple(sample_indices(len(paths), FRAME_COUNT))}
    for _ in range(MAX_DRAWS - 1):
        candidates.add(tuple(sample_indices(len(paths), FRAME_COUNT, training=True, rng=rng)))
    if len(candidates) < 2:
        return None

    images = {}
    for index in sorted({index for candidate in candidates for index in candidate}):
        with Image.open(frame_path(root, paths[index])) as source:
            images[index] = ssim_thumbnail(source.convert("RGB"))
    scores, cache = [], {}
    for candidate in sorted(candidates):
        for left, right in combinations(candidate, 2):
            if (left, right) not in cache:
                cache[left, right] = float(structural_similarity(images[left], images[right], data_range=255))
        maximum = max(cache[pair] for pair in combinations(candidate, 2))
        scores.append({"indices": list(candidate), "max_pair_ssim": maximum})
    low = min(scores, key=lambda score: score["max_pair_ssim"])
    high = max(scores, key=lambda score: score["max_pair_ssim"])
    return {"low": low, "high": high} if low["max_pair_ssim"] < SIMILARITY_THRESHOLD <= high["max_pair_ssim"] else None


def prepare_natural_pairs(manifest: dict, root: Path, path: Path) -> dict:
    """Save or verify one deterministic selection shared by every checkpoint."""
    protocol = {"manifest_fingerprint": manifest["fingerprint"], "split": "val", "seed": PAIR_SEED,
                "num_frames": FRAME_COUNT, "threshold": SIMILARITY_THRESHOLD, "candidate_draws_per_sample": MAX_DRAWS}
    if path.exists():
        plan = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(plan, dict) or any(plan.get(key) != value for key, value in protocol.items())
                or plan.get("fingerprint") != digest({key: value for key, value in plan.items() if key != "fingerprint"})):
            raise ValueError(f"Saved natural frame selections do not match this protocol and manifest: {path}")
        return plan

    records = records_for_split(manifest, "val")
    short, pairs = 0, []
    for record in tqdm(records, desc="Scoring paired natural inputs"):
        sample_id, paths = record["sample_id"], record["frames"]
        if len(paths) < FRAME_COUNT:
            short += 1
            continue
        selection = _score_candidates(root, paths, random.Random(stable_seed(PAIR_SEED, f"natural:{sample_id}")))
        if selection is not None:
            pairs.append({"sample_id": sample_id, **selection})
    plan = {**protocol, "validation_samples": len(records), "fewer_than_eight_frames": short,
            "without_threshold_separation": len(records) - len(pairs) - short, "pairs": pairs}
    plan["fingerprint"] = digest(plan)
    write_json(path, plan, atomic=True)
    return plan


@torch.inference_mode()
def analyze_natural_pairs(checkpoint_paths: list[str], output: Path, pairs_path: Path, data_root: str | None = None,
                          manifest_path: str | None = None, device_name: str = "auto", num_workers: int | None = None,
                          batch_size: int | None = None) -> dict:
    device = resolve_device(device_name)
    first = load_checkpoint(checkpoint_paths[0])
    input_config = first["config"]["data"]
    manifest_file = project_path(manifest_path) if manifest_path else project_path(checkpoint_paths[0]).parent / "manifest.json"
    manifest = load_manifest(manifest_file)
    validate_checkpoint_manifest(first, manifest)
    if input_config["num_frames"] != FRAME_COUNT:
        raise ValueError("Natural frame comparison requires checkpoints configured for eight frames.")
    root = project_path(data_root or input_config["root"])
    with stage("Preparing shared natural frame selections"):
        plan = prepare_natural_pairs(manifest, root, pairs_path)
    selected = {condition: {row["sample_id"]: row[condition]["indices"] for row in plan["pairs"]}
                for condition in ("low", "high")}
    summary = {"manifest_fingerprint": manifest["fingerprint"], "pairs_fingerprint": plan["fingerprint"],
               "num_samples": len(plan["pairs"]), "validation_samples": plan["validation_samples"],
               "fewer_than_eight_frames": plan["fewer_than_eight_frames"],
               "without_threshold_separation": plan["without_threshold_separation"], "models": []}
    per_model = {}
    for number, path in enumerate(checkpoint_paths, start=1):
        checkpoint = first if number == 1 else load_checkpoint(path)
        validate_checkpoint_manifest(checkpoint, manifest)
        config = copy.deepcopy(checkpoint["config"])
        if any(config["data"][key] != input_config[key] for key in ("num_frames", "image_size")):
            raise ValueError("Compared checkpoints must use the same image size and frame count.")
        if not plan["pairs"]:
            continue
        config["data"]["root"] = str(root)
        if num_workers is not None:
            config["data"]["num_workers"] = num_workers
        if batch_size is not None:
            config["train"]["batch_size"] = batch_size
        pooling = config["model"]["pooling"]
        label = f"{number:02d}_{pooling}"
        model = model_from_checkpoint(checkpoint, device)
        predictions, conditions = {}, {}
        for condition, indices in selected.items():
            folder = output / label / condition
            folder.mkdir(parents=True)
            _, loader = make_loader(config, manifest, "val", device, frame_indices=indices)
            metrics, sample_ids, targets, logits = infer(model, loader, device, amp=False, diagnostics_path=folder / "frame_diagnostics.jsonl")
            if sample_ids != [row["sample_id"] for row in plan["pairs"]]:
                raise ValueError("Natural predictions and saved frame selections have different sample orders.")
            save_evaluation(folder, metrics, sample_ids, targets, logits)
            predictions[condition] = logits.argmax(axis=1)
            conditions[condition] = {key: metrics[key] for key in ("top1", "top3", "macro_f1", "missing_classes")}
        low, high = predictions["low"], predictions["high"]
        transitions = correct_to_wrong(low == targets, high == targets)
        summary["models"].append({"model": label, "backbone": config["model"].get("backbone", "resnet18"),
                                  "pooling": pooling, "checkpoint": str(project_path(path)), "conditions": conditions,
                                  "maxsoft_density": config["model"].get("maxsoft_density", "none") if pooling == "maxsoft" else None,
                                  "prediction_flip_rate": float(np.mean(low != high)), **transitions})
        per_model[label] = predictions
        del model
    paired = []
    for (reference, left), (candidate, right) in combinations(per_model.items(), 2):
        common_correct = (left["low"] == targets) & (right["low"] == targets)
        paired.append({"reference": reference, "candidate": candidate,
                       "common_originally_correct": int(common_correct.sum()),
                       "reference_result": correct_to_wrong(common_correct, left["high"] == targets),
                       "candidate_result": correct_to_wrong(common_correct, right["high"] == targets)})
    summary["paired_correct_to_wrong"] = paired
    write_json(output / "summary.json", summary, atomic=True)
    print(f"Natural frame comparison saved to {output} ({summary['num_samples']} paired samples).", flush=True)
    return summary
