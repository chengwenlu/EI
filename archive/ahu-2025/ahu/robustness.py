"""Controlled repetition experiments on existing classifiers, with no updates."""

from __future__ import annotations

from contextlib import nullcontext
import copy
import csv
from itertools import combinations
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm

from .common import plotting_pyplot, project_path, stable_seed, write_json
from .constants import CLASSES
from .diagnostics import write_frame_diagnostics
from .engine import load_checkpoint, make_loader, model_from_checkpoint, resolve_device, validate_checkpoint_manifest
from .metadata import load_manifest
from .metrics import classification_metrics, correct_to_wrong, probabilities, save_evaluation
from .runtime import stage


def select_anchors(sample_ids: list[str], mask: torch.Tensor, seed: int = 42) -> torch.Tensor:
    positions = []
    for sample_id, row in zip(sample_ids, mask):
        valid = row.nonzero(as_tuple=True)[0]
        if not len(valid):
            raise ValueError("Cannot select an anchor from an empty sample.")
        positions.append(int(valid[stable_seed(seed, sample_id) % len(valid)]))
    return torch.tensor(positions, dtype=torch.long, device=mask.device)


def append_repeated_features(features: torch.Tensor, mask: torch.Tensor, anchors: torch.Tensor, extra_copies: int):
    if extra_copies < 0:
        raise ValueError("extra_copies must be nonnegative.")
    if extra_copies == 0:
        return features, mask
    indices = torch.arange(len(features), device=features.device)
    copies = features[indices, anchors].unsqueeze(1).expand(-1, extra_copies, -1)
    valid = torch.ones(len(features), extra_copies, dtype=torch.bool, device=mask.device)
    return torch.cat((features, copies), dim=1), torch.cat((mask, valid), dim=1)


def paired_repetition_transitions(per_model: dict, copies: list[int]) -> list[dict]:
    comparisons = []
    for (reference, left), (candidate, right) in combinations(per_model.items(), 2):
        conditions = []
        for k in copies:
            left_rows, right_rows = left[k], right[k]
            if ([tuple(row[key] for key in ("sample_id", "target", "anchor_frame")) for row in left_rows]
                    != [tuple(row[key] for key in ("sample_id", "target", "anchor_frame")) for row in right_rows]):
                raise ValueError("Compared repetition experiments must use the same samples, labels and anchors.")
            common_correct = [lrow["baseline_prediction"] == lrow["target"] == rrow["baseline_prediction"]
                              for lrow, rrow in zip(left_rows, right_rows)]
            reference_result = correct_to_wrong(common_correct, [row["target"] == row["prediction"] for row in left_rows])
            candidate_result = correct_to_wrong(common_correct, [row["target"] == row["prediction"] for row in right_rows])
            conditions.append({"extra_copies": k, "common_originally_correct": reference_result["originally_correct"],
                               "reference": reference_result, "candidate": candidate_result})
        comparisons.append({"reference": reference, "candidate": candidate, "conditions": conditions})
    return comparisons


@torch.inference_mode()
def analyze_predictions(checkpoint_paths: list[str], output: Path, data_root: str | None = None, manifest_path: str | None = None, split: str = "val", device_name: str = "auto", num_workers: int | None = None, copies: tuple[int, ...] = (0, 1, 2, 4, 8), batch_size: int | None = None):
    copies = sorted({0, *copies})
    if any(k < 0 for k in copies):
        raise ValueError("Repeated frame counts must be nonnegative.")
    device = resolve_device(device_name)
    with stage(f"Reading checkpoint {project_path(checkpoint_paths[0])}"):
        first = load_checkpoint(checkpoint_paths[0])
    manifest_file = project_path(manifest_path) if manifest_path else project_path(checkpoint_paths[0]).parent / "manifest.json"
    with stage(f"Reading manifest {manifest_file}"):
        manifest = load_manifest(manifest_file)
    first_config = first["config"]
    reports = []
    per_model = {}
    for number, checkpoint_path in enumerate(checkpoint_paths):
        checkpoint = first if number == 0 else load_checkpoint(checkpoint_path)
        validate_checkpoint_manifest(checkpoint, manifest)
        config = copy.deepcopy(checkpoint["config"])
        if any(config["data"][key] != first_config["data"][key] for key in ("num_frames", "image_size")):
            raise ValueError("Compared checkpoints must use the same image size and frame count.")
        config["data"]["root"] = data_root or first_config["data"]["root"]
        if num_workers is not None:
            config["data"]["num_workers"] = num_workers
        if batch_size is not None:
            config["train"]["batch_size"] = batch_size
        _, loader = make_loader(config, manifest, split, device, training=False)
        with stage(f"Initializing repetition model {number + 1} on {device}"):
            model = model_from_checkpoint(checkpoint, device)
        label = f"{number + 1:02d}_{config['model']['pooling']}"
        folder = output / label
        folder.mkdir(parents=True)
        logits_by_copies = {k: [] for k in copies}
        rows, targets, sample_ids = [], [], []
        max_control_error = 0.0
        diagnostic_context = ((folder / "frame_diagnostics.jsonl").open("w", encoding="utf-8")
                              if model.pooling.mode == "maxsoft" else nullcontext(None))
        with diagnostic_context as diagnostic_file:
            for batch in tqdm(loader, desc=f"Repetition {label}"):
                frames, mask = (batch[key].to(device) for key in ("frames", "mask"))
                features = model.encode(frames, mask)
                original = model.classify_features(features, mask)
                anchors = select_anchors(batch["sample_ids"], mask)
                indices = torch.arange(len(mask), device=device)
                baseline_logits = original["logits"].cpu().numpy()
                baseline_probs = probabilities(baseline_logits)
                control = model.classify_features(features.repeat_interleave(2, dim=1), mask.repeat_interleave(2, dim=1))["logits"]
                error = (control - original["logits"]).abs().max().item()
                max_control_error = max(max_control_error, error)
                if not torch.allclose(control, original["logits"], rtol=1e-5, atol=1e-5):
                    raise RuntimeError("Uniform repetition changed predictions. Check pooling masks before interpreting this experiment.")
                for k in copies:
                    repeated, repeated_mask = append_repeated_features(features, mask, anchors, k)
                    result = original if k == 0 else model.classify_features(repeated, repeated_mask)
                    logits = result["logits"].cpu().numpy()
                    if diagnostic_file is not None:
                        repeated_paths = [paths + [paths[int(anchor)]] * k
                                          for paths, anchor in zip(batch["frame_paths"], anchors.tolist())]
                        write_frame_diagnostics(diagnostic_file, result, batch["sample_ids"], repeated_mask,
                                                repeated_paths, extra_copies=k)
                    probs = probabilities(logits)
                    logits_by_copies[k].append(logits)
                    anchor_mass = base_mass = None
                    if result["weights"] is not None:
                        anchor_mass = result["weights"][indices, anchors] + (result["weights"][:, -k:].sum(dim=1) if k else 0)
                        base_mass = original["weights"][indices, anchors]
                    for index, sample_id in enumerate(batch["sample_ids"]):
                        target = int(batch["targets"][index])
                        rows.append({
                            "sample_id": sample_id, "target": CLASSES[target], "extra_copies": k,
                            "valid_base_frames": int(mask[index].sum()),
                            "anchor_frame": batch["frame_paths"][index][int(anchors[index])],
                            "baseline_prediction": CLASSES[int(baseline_logits[index].argmax())],
                            "prediction": CLASSES[int(logits[index].argmax())],
                            "prediction_flipped": bool(logits[index].argmax() != baseline_logits[index].argmax()),
                            "probability_l1_change": float(np.abs(probs[index] - baseline_probs[index]).sum()),
                            "target_probability_delta": float(probs[index, target] - baseline_probs[index, target]),
                            "baseline_anchor_weight": float(base_mass[index]) if base_mass is not None else None,
                            "repeated_anchor_group_weight": float(anchor_mass[index]) if anchor_mass is not None else None,
                        })
                targets.extend(batch["targets"].tolist())
                sample_ids.extend(batch["sample_ids"])
        base_logits = np.concatenate(logits_by_copies[0])
        base_metrics = classification_metrics(targets, base_logits)
        baseline_folder = folder / "baseline"
        baseline_folder.mkdir()
        with stage(f"Saving baseline predictions to {baseline_folder}"):
            save_evaluation(baseline_folder, base_metrics, sample_ids, targets, base_logits)
        conditions = []
        rows_by_copies = {}
        for k in copies:
            logits = np.concatenate(logits_by_copies[k])
            metrics = classification_metrics(targets, logits)
            selected = [row for row in rows if row["extra_copies"] == k]
            rows_by_copies[k] = selected
            transitions = correct_to_wrong([row["target"] == row["baseline_prediction"] for row in selected],
                                           [row["target"] == row["prediction"] for row in selected])
            conditions.append({"extra_copies": k, **{key: metrics[key] for key in ("top1", "top3", "top5", "macro_f1")},
                               **{f"delta_{key}": metrics[key] - base_metrics[key] for key in ("top1", "top3", "top5", "macro_f1")},
                               **transitions,
                               "prediction_flip_rate": float(np.mean([r["prediction_flipped"] for r in selected])),
                               "mean_probability_l1_change": float(np.mean([r["probability_l1_change"] for r in selected])),
                               "mean_anchor_group_weight": float(np.mean([r["repeated_anchor_group_weight"] for r in selected])) if original["weights"] is not None else None})
        with (folder / "per_sample.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        report = {"model": label, "backbone": config["model"].get("backbone", "resnet18"), "pooling": config["model"]["pooling"],
                  "maxsoft_density": config["model"].get("maxsoft_density", "none") if config["model"]["pooling"] == "maxsoft" else None,
                  "anchor_weight_semantics": "not_applicable" if original["weights"] is None else "forward_pooling_attention",
                  "checkpoint": str(project_path(checkpoint_path)), "split": split, "num_samples": len(targets),
                  "uniform_repetition_max_logit_error": max_control_error, "conditions": conditions}
        with stage(f"Saving repetition statistics to {folder}"):
            write_json(folder / "summary.json", report)
        reports.append(report)
        per_model[label] = rows_by_copies
        del model
    summary = {"manifest_fingerprint": manifest["fingerprint"], "anchor_seed": 42, "extra_copies": copies, "models": reports,
               "paired_correct_to_wrong": paired_repetition_transitions(per_model, copies),
               "interpretation": "Frames are preserved and copies of a deterministic existing frame are appended. Cached eval-mode embeddings are repeated for these independent frame encoders. Metrics are validation results when split=val."}
    with stage(f"Saving repetition summary to {output}"):
        write_json(output / "summary.json", summary)
    with stage(f"Rendering prediction changes {output / 'prediction_changes.png'}"):
        plot_prediction_changes(reports, output)
    print(f"Prediction sensitivity report saved to {output}.", flush=True)
    return summary


def plot_prediction_changes(reports: list[dict], output: Path):
    plt = plotting_pyplot()
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    for report in reports:
        x = [row["extra_copies"] for row in report["conditions"]]
        for axis, key, title in zip(axes, ("delta_top3", "delta_macro_f1", "prediction_flip_rate"), ("Top-3 change", "Macro-F1 change", "Prediction flip rate")):
            axis.plot(x, [row[key] for row in report["conditions"]], marker="o", label=report["model"])
            axis.set(xlabel="Extra copies of one existing frame", ylabel=title)
            axis.axhline(0, color="gray", linewidth=0.6)
            axis.legend()
    figure.tight_layout()
    figure.savefig(output / "prediction_changes.png", dpi=160)
    plt.close(figure)
