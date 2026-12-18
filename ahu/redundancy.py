"""Training-free similarity measurements on real, unpadded AHU frames."""

from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from skimage.metrics import structural_similarity
from tqdm import tqdm

from .common import plotting_pyplot, write_json
from .metadata import frame_path, records_for_split, sample_indices


def similarity_matrix(images: list[np.ndarray]) -> np.ndarray:
    count = len(images)
    matrix = np.eye(count, dtype=np.float64)
    for left in range(count):
        for right in range(left + 1, count):
            value = structural_similarity(images[left], images[right], data_range=255)
            matrix[left, right] = matrix[right, left] = float(value)
    return matrix


def similarity_statistics(matrix: np.ndarray, threshold: float) -> dict:
    count = len(matrix)
    if matrix.shape != (count, count):
        raise ValueError("Similarity matrix must be square.")
    if count < 2:
        return {"pair_fraction": None, "frame_coverage": None, "pairs": 0, "similar_pairs": 0}
    upper = matrix[np.triu_indices(count, k=1)]
    similar = matrix >= threshold
    np.fill_diagonal(similar, False)
    return {
        "pair_fraction": float((upper >= threshold).mean()),
        "frame_coverage": float(similar.any(axis=1).mean()),
        "pairs": len(upper), "similar_pairs": int((upper >= threshold).sum()),
    }


def describe(values) -> dict:
    values = np.asarray([value for value in values if value is not None], dtype=float)
    if not len(values):
        return {"count": 0, "mean": None, "median": None, "p25": None, "p75": None}
    return {"count": len(values), "mean": float(values.mean()), "median": float(np.median(values)), "p25": float(np.quantile(values, 0.25)), "p75": float(np.quantile(values, 0.75))}


def decoded_fingerprint(image: Image.Image) -> str:
    return hashlib.sha256(f"{image.width}x{image.height}:RGB:".encode() + image.tobytes()).hexdigest()


def save_contact_sheet(root: Path, pairs: list[dict], path: Path):
    if not pairs:
        return
    width, row_height = 640, 270
    sheet = Image.new("RGB", (width, row_height * len(pairs)), "white")
    draw = ImageDraw.Draw(sheet)
    for row, pair in enumerate(pairs):
        y = row * row_height
        draw.text((8, y + 3), f"sample {pair['sample_id']}    SSIM {pair['ssim']:.5f}", fill="black")
        for column, key in enumerate(("left", "right")):
            relative = pair[key]
            with Image.open(frame_path(root, relative)) as source:
                image = ImageOps.contain(source.convert("RGB"), (304, 224))
            sheet.paste(image, (8 + column * 320, y + 25))
            draw.text((8 + column * 320, y + 249), relative, fill="black")
    sheet.save(path)


def plot_distributions(rows: list[dict], thresholds: list[float], output: Path):
    plt = plotting_pyplot()
    figure, axes = plt.subplots(2, len(thresholds), figsize=(5 * len(thresholds), 7), squeeze=False)
    for row, view in enumerate(("sequence", "model_input")):
        for column, threshold in enumerate(thresholds):
            key = f"{view}_ssim_{threshold:.2f}_coverage"
            values = [r[key] for r in rows if r[key] is not None]
            axis = axes[row, column]
            axis.hist(values, bins=np.linspace(0, 1, 21), edgecolor="white")
            axis.set(xlabel="Fraction of frames with a similar peer", ylabel="Samples", title=f"{view}, SSIM >= {threshold:.2f}", xlim=(0, 1))
    figure.tight_layout()
    figure.savefig(output / "similarity_distributions.png", dpi=150)
    plt.close(figure)


def analyze_data(manifest: dict, root: Path, output: Path, split: str = "all", num_frames: int = 8, max_frames: int = 64, thresholds: tuple[float, ...] = (0.90, 0.95, 0.98), limit_samples: int | None = None, thumbnail_size: int = 64):
    if num_frames < 1 or max_frames < 2 or thumbnail_size < 7:
        raise ValueError("num_frames >= 1, max_frames >= 2, and thumbnail_size >= 7 are required.")
    if limit_samples is not None and limit_samples < 1:
        raise ValueError("limit_samples must be positive.")
    thresholds = sorted(set(float(t) for t in thresholds))
    if not thresholds or any(t < -1 or t > 1 for t in thresholds) or len({f"{t:.2f}" for t in thresholds}) != len(thresholds):
        raise ValueError("Use distinct SSIM thresholds in [-1,1], separated by at least 0.01.")
    records = records_for_split(manifest, split)
    if limit_samples:
        records = records[:limit_samples]
    rows, top_pairs = [], []
    hash_samples = defaultdict(set)
    split_by_id = {sample_id: name for name, ids in manifest["splits"].items() for sample_id in ids}
    for record in tqdm(records, desc="Frame similarity"):
        paths = record["frames"]
        indices = {"sequence": sample_indices(len(paths), max_frames), "model_input": sample_indices(len(paths), num_frames)}
        needed = set(indices["sequence"]) | set(indices["model_input"])
        thumbnails, hashes = {}, []
        for index, relative in enumerate(paths):
            with Image.open(frame_path(root, relative)) as source:
                image = source.convert("RGB")
                fingerprint = decoded_fingerprint(image)
                hashes.append(fingerprint)
                hash_samples[fingerprint].add(record["sample_id"])
                if index in needed:
                    thumbnails[index] = np.asarray(image.convert("L").resize((thumbnail_size, thumbnail_size), Image.Resampling.BILINEAR))
        row = {"sample_id": record["sample_id"], "folder": record["folder"], "primary_label": record["labels"][0], "num_valid_frames": len(paths),
               "exact_duplicate_frames": len(hashes) - len(set(hashes)), "exact_duplicate_fraction": 1 - len(set(hashes)) / len(hashes)}
        for view, chosen in indices.items():
            matrix = similarity_matrix([thumbnails[index] for index in chosen])
            row[f"{view}_frames_examined"] = len(chosen)
            row[f"{view}_covers_all_valid_frames"] = len(chosen) == len(paths)
            row[f"{view}_exact_duplicate_fraction"] = 1 - len({hashes[index] for index in chosen}) / len(chosen)
            upper = matrix[np.triu_indices(len(chosen), k=1)]
            row[f"{view}_mean_pair_ssim"] = float(upper.mean()) if len(upper) else None
            for threshold in thresholds:
                result = similarity_statistics(matrix, threshold)
                row[f"{view}_ssim_{threshold:.2f}_coverage"] = result["frame_coverage"]
                row[f"{view}_ssim_{threshold:.2f}_pair_fraction"] = result["pair_fraction"]
            if view == "model_input" and len(chosen) > 1:
                lefts, rights = np.triu_indices(len(chosen), k=1)
                best = int(upper.argmax())
                top_pairs.append({"sample_id": record["sample_id"], "ssim": float(upper[best]), "left": paths[chosen[int(lefts[best])]], "right": paths[chosen[int(rights[best])]]})
        rows.append(row)
    if not rows:
        raise ValueError("No samples selected for analysis.")
    with (output / "per_sample.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    cross_sample = [{"decoded_sha256": key, "sample_ids": sorted(ids, key=int), "splits": sorted({split_by_id[i] for i in ids})}
                    for key, ids in hash_samples.items() if len(ids) > 1]
    write_json(output / "cross_sample_duplicates.json", cross_sample)
    summary = {
        "manifest_fingerprint": manifest["fingerprint"], "split": split, "limit_samples": limit_samples,
        "num_samples": len(rows), "num_frames": sum(r["num_valid_frames"] for r in rows),
        "singleton_samples_excluded_from_pair_statistics": sum(r["num_valid_frames"] == 1 for r in rows),
        "sequence_frame_cap": max_frames, "model_input_frame_count": num_frames, "thumbnail_size": thumbnail_size,
        "thresholds": thresholds, "sequence_subsampled_samples": sum(not r["sequence_covers_all_valid_frames"] for r in rows),
        "total_exact_duplicate_frames_within_samples": sum(r["exact_duplicate_frames"] for r in rows),
        "cross_sample_duplicate_hashes": len(cross_sample),
        "cross_split_duplicate_hashes": sum(len(item["splits"]) > 1 for item in cross_sample),
        "exact_duplicate_fraction_per_sample": describe(r["exact_duplicate_fraction"] for r in rows),
        "interpretation": "These are similarity measurements on processed frames. High similarity alone does not establish diagnostic redundancy or classification harm. Sequence statistics above the cap are subsample estimates. Model-input statistics use unique uniform samples without padding.",
        "views": {},
    }
    for view in ("sequence", "model_input"):
        summary["views"][view] = {f"{threshold:.2f}": {
            "frame_coverage_per_sample": describe(r[f"{view}_ssim_{threshold:.2f}_coverage"] for r in rows),
            "pair_fraction_per_sample": describe(r[f"{view}_ssim_{threshold:.2f}_pair_fraction"] for r in rows),
        } for threshold in thresholds}
    write_json(output / "summary.json", summary)
    pairs = sorted(top_pairs, key=lambda item: (-item["ssim"], int(item["sample_id"])))[:8]
    write_json(output / "example_pairs.json", pairs)
    save_contact_sheet(root, pairs, output / "similar_pairs.jpg")
    plot_distributions(rows, thresholds, output)
    print(f"Similarity report saved to {output}. This command did not train a model.")
    return summary
