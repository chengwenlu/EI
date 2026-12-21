"""Training-free similarity measurements on real, unpadded AHU frames."""

from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile

from .runtime import preload_optional_torch, stage

preload_optional_torch()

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


def ssim_thumbnail(image: Image.Image, size: int = 64) -> np.ndarray:
    return np.asarray(image.convert("L").resize((size, size), Image.Resampling.BILINEAR))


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
    path = output / "similarity_distributions.png"
    temporary = None
    with stage(f"Rendering distribution plot {path}"):
        plt = plotting_pyplot()
        figure, axes = plt.subplots(2, len(thresholds), figsize=(5 * len(thresholds), 7), squeeze=False)
        try:
            for row, view in enumerate(("sequence", "model_input")):
                for column, threshold in enumerate(thresholds):
                    key = f"{view}_ssim_{threshold:.2f}_coverage"
                    values = [r[key] for r in rows if r[key] is not None]
                    axis = axes[row, column]
                    axis.hist(values, bins=np.linspace(0, 1, 21), edgecolor="white")
                    axis.set(xlabel="Fraction of frames with a similar peer", ylabel="Samples", title=f"{view}, SSIM >= {threshold:.2f}", xlim=(0, 1))
            figure.tight_layout()
            with tempfile.NamedTemporaryFile(dir=output, prefix=".similarity_distributions-", suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
            figure.savefig(temporary, format="png", dpi=150)
            temporary.replace(path)
        finally:
            plt.close(figure)
            if temporary is not None and temporary.exists():
                temporary.unlink()
    return path


def restore_distribution_plot(input_dir: Path, output: Path | None = None) -> Path:
    """Render saved coverage statistics using the original report thresholds."""
    input_dir = Path(input_dir)
    summary_path = input_dir / "summary.json"
    csv_path = input_dir / "per_sample.csv"
    with stage(f"Reading saved statistics from {input_dir}"):
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read {summary_path}. {exc}") from exc
        if not isinstance(summary, dict):
            raise ValueError(f"Invalid {summary_path}. Expected a JSON object.")
        thresholds = summary.get("thresholds")
        if not isinstance(thresholds, list) or not thresholds:
            raise ValueError(f"Invalid {summary_path}. Expected a nonempty thresholds list.")
        if any(type(value) not in (int, float) or not math.isfinite(value) or not -1 <= value <= 1 for value in thresholds):
            raise ValueError(f"Invalid {summary_path}. SSIM thresholds must be finite numbers in [-1,1].")
        if len({f"{value:.2f}" for value in thresholds}) != len(thresholds):
            raise ValueError(f"Invalid {summary_path}. Threshold column names must be distinct.")
        sample_count = summary.get("num_samples")
        if type(sample_count) is not int or sample_count < 1:
            raise ValueError(f"Invalid {summary_path}. num_samples must be a positive integer.")
        keys = [f"{view}_ssim_{threshold:.2f}_coverage"
                for view in ("sequence", "model_input") for threshold in thresholds]
        rows = []
        try:
            with csv_path.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle, strict=True)
                fields = reader.fieldnames or []
                if len(set(fields)) != len(fields):
                    raise ValueError("Duplicate CSV column names")
                missing = set(keys) - set(fields)
                if missing:
                    raise ValueError(f"Missing coverage columns {', '.join(sorted(missing))}")
                for number, saved in enumerate(reader, start=2):
                    if None in saved:
                        raise ValueError(f"Too many values on CSV row {number}")
                    row = {}
                    for key in keys:
                        value = saved[key]
                        if value is None:
                            raise ValueError(f"Missing {key} on CSV row {number}")
                        row[key] = float(value) if value.strip() else None
                        if row[key] is not None and (not math.isfinite(row[key]) or not 0 <= row[key] <= 1):
                            raise ValueError(f"Invalid coverage {value!r} for {key} on CSV row {number}")
                    rows.append(row)
        except (OSError, ValueError, csv.Error) as exc:
            raise ValueError(f"Cannot read {csv_path}. {exc}") from exc
        if len(rows) != sample_count:
            raise ValueError(f"Invalid {csv_path}. Expected {sample_count} samples from summary.json, found {len(rows)}.")
    output = Path(output) if output is not None else input_dir
    output.mkdir(parents=True, exist_ok=True)
    return plot_distributions(rows, thresholds, output)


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
                    thumbnails[index] = ssim_thumbnail(image, thumbnail_size)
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
    with stage(f"Saving per-sample statistics to {output / 'per_sample.csv'}"):
        with (output / "per_sample.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    cross_sample = [{"decoded_sha256": key, "sample_ids": sorted(ids, key=int), "splits": sorted({split_by_id[i] for i in ids})}
                    for key, ids in hash_samples.items() if len(ids) > 1]
    with stage("Saving cross-sample duplicate records"):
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
    with stage(f"Saving analysis summary to {output / 'summary.json'}"):
        write_json(output / "summary.json", summary)
    pairs = sorted(top_pairs, key=lambda item: (-item["ssim"], int(item["sample_id"])))[:8]
    with stage("Saving similar-frame examples"):
        write_json(output / "example_pairs.json", pairs)
        save_contact_sheet(root, pairs, output / "similar_pairs.jpg")
    plot_distributions(rows, thresholds, output)
    print(f"Similarity report saved to {output}.", flush=True)
    return summary
