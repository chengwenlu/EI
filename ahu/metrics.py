"""Single-label Top-k metrics in the fixed official 13-class order."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from .common import plotting_pyplot, write_json
from .constants import CLASSES
from .runtime import stage


def classification_metrics(targets, logits) -> dict:
    targets = np.asarray(targets, dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float64)
    if targets.ndim != 1 or logits.shape != (len(targets), len(CLASSES)) or not len(targets):
        raise ValueError("Expected nonempty targets [N] and logits [N,13].")
    if not np.isfinite(logits).all() or np.any((targets < 0) | (targets >= len(CLASSES))):
        raise ValueError("Invalid targets or non-finite predictions.")
    ranked = np.argsort(-logits, axis=1, kind="stable")
    predictions = ranked[:, 0]
    result = {f"top{k}": float((ranked[:, :k] == targets[:, None]).any(axis=1).mean()) for k in (1, 3, 5)}
    result.update({
        "macro_f1": float(f1_score(targets, predictions, labels=range(len(CLASSES)), average="macro", zero_division=0)),
        "num_samples": len(targets),
        "missing_classes": [CLASSES[i] for i in range(len(CLASSES)) if not np.any(targets == i)],
        "per_class": classification_report(targets, predictions, labels=list(range(len(CLASSES))), target_names=CLASSES, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(targets, predictions, labels=list(range(len(CLASSES)))).tolist(),
    })
    return result


def probabilities(logits):
    values = np.asarray(logits, dtype=np.float64)
    values = np.exp(values - values.max(axis=-1, keepdims=True))
    return values / values.sum(axis=-1, keepdims=True)


def correct_to_wrong(reference_correct, perturbed_correct) -> dict:
    reference = np.asarray(reference_correct, dtype=bool)
    perturbed = np.asarray(perturbed_correct, dtype=bool)
    if reference.ndim != 1 or reference.shape != perturbed.shape:
        raise ValueError("Correctness must be aligned per sample.")
    eligible = int(reference.sum())
    changed = int((reference & ~perturbed).sum())
    return {"originally_correct": eligible, "correct_to_wrong_count": changed,
            "correct_to_wrong_rate": changed / eligible if eligible else None}


def save_evaluation(output: Path, metrics: dict, sample_ids: list[str], targets, logits):
    write_json(output / "metrics.json", metrics)
    probs = probabilities(logits)
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "target", "prediction"] + [f"p_{name}" for name in CLASSES])
        for sample_id, target, row in zip(sample_ids, targets, probs):
            writer.writerow([sample_id, CLASSES[int(target)], CLASSES[int(row.argmax())], *row.tolist()])
    plot_confusion(metrics["confusion_matrix"], output / "confusion_matrix.png")


def plot_confusion(matrix, path: Path):
    with stage(f"Rendering confusion matrix {path}"):
        plt = plotting_pyplot()
        figure, axis = plt.subplots(figsize=(11, 9))
        try:
            image = axis.imshow(matrix, cmap="Blues")
            axis.set(xticks=range(len(CLASSES)), yticks=range(len(CLASSES)), xticklabels=CLASSES, yticklabels=CLASSES, xlabel="Prediction", ylabel="Target", title="AHU sample-level confusion matrix")
            plt.setp(axis.get_xticklabels(), rotation=55, ha="right")
            figure.colorbar(image, ax=axis)
            figure.tight_layout()
            figure.savefig(path, dpi=160)
        finally:
            plt.close(figure)
