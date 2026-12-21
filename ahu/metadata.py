"""Dataset indexing independent of PyTorch. Source data are only ever read."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path, PurePosixPath
import random
import re

from .common import digest
from .constants import CLASSES, CLASS_TO_INDEX, SCHEMA_VERSION

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def natural_key(value: str):
    return tuple((0, int(part)) if part.isdigit() else (1, part.lower()) for part in re.split(r"(\d+)", value))


def parse_folder(name: str) -> tuple[str, list[str]]:
    match = re.fullmatch(r"(\d+)_(.+)", name)
    if not match:
        raise ValueError(f"Invalid AHU folder name: {name}")
    labels = match.group(2).split(",")
    if any(label not in CLASS_TO_INDEX for label in labels):
        raise ValueError(f"Invalid or unknown labels in folder: {name}")
    return str(int(match.group(1))), labels


def read_noise_keys(path: Path) -> set[str]:
    """Match the final two components of both Linux and Windows absolute paths."""
    keys = set()
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.strip().replace("\\", "/").rstrip("/").split("/")
        if len(parts) < 2 or not all(parts[-2:]) or any(p in {".", ".."} for p in parts[-2:]):
            raise ValueError(f"Malformed noise path at {path}:{number}")
        keys.add("/".join(parts[-2:]))
    return keys


def frame_path(root: Path, relative: str) -> Path:
    parts = PurePosixPath(relative)
    if parts.is_absolute() or ".." in parts.parts or "\\" in relative or ":" in relative:
        raise ValueError(f"Frame path must be relative and portable: {relative}")
    path = root.joinpath(*parts.parts)
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"Frame path escapes data root: {relative}") from exc
    return path


def scan_dataset(root: Path, verify_images: bool = True) -> tuple[list[dict], dict]:
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"AHU data directory not found: {root}")
    noise_path = root / "noise_files.txt"
    if not noise_path.is_file():
        raise FileNotFoundError(f"Expected official noise list: {noise_path}")
    noise_keys = read_noise_keys(noise_path)
    records, excluded, corrupt = [], [], []
    seen_ids, matched_noise = set(), set()
    raw_frames = 0
    directories = sorted((p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")), key=lambda p: natural_key(p.name))
    for folder in directories:
        sample_id, labels = parse_folder(folder.name)
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate sample ID: {sample_id}")
        seen_ids.add(sample_id)
        frames = []
        for path in sorted(folder.iterdir(), key=lambda p: natural_key(p.name)):
            if not path.is_file() or path.name.startswith(".") or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            raw_frames += 1
            key = f"{folder.name}/{path.name}"
            if key in noise_keys:
                matched_noise.add(key)
                continue
            if verify_images:
                from PIL import Image

                try:
                    with Image.open(path) as image:
                        image.convert("RGB").load()
                except (OSError, ValueError) as exc:
                    corrupt.append({"path": key, "error": str(exc)})
                    continue
            frames.append(key)
        if not frames:
            excluded.append({"sample_id": sample_id, "folder": folder.name, "reason": "no_valid_frames"})
            continue
        records.append({"sample_id": sample_id, "folder": folder.name, "labels": labels, "target": CLASS_TO_INDEX[labels[0]], "frames": frames})
    audit = {
        "source_folders": len(directories), "raw_frames": raw_frames,
        "noise_entries": len(noise_keys), "noise_frames_excluded": len(matched_noise),
        "unmatched_noise_entries": sorted(noise_keys - matched_noise),
        "image_contents_verified": verify_images,
        "corrupt_frames_excluded": corrupt, "excluded_samples": excluded,
        "usable_samples": len(records), "usable_frames": sum(len(r["frames"]) for r in records),
        "multi_label_samples": sum(len(set(r["labels"])) > 1 for r in records),
        "comma_label_samples": sum(len(r["labels"]) > 1 for r in records),
        "repeated_label_samples": [{"sample_id": r["sample_id"], "folder": r["folder"], "labels": r["labels"]} for r in records if len(set(r["labels"])) < len(r["labels"])],
        "singleton_samples": sum(len(r["frames"]) == 1 for r in records),
        "samples_below_8_frames": sum(len(r["frames"]) < 8 for r in records),
    }
    return records, audit


def manifest_fingerprint(manifest: dict) -> str:
    return digest({key: manifest[key] for key in ("schema_version", "classes", "samples", "splits", "split_protocol")})


def _class_support(records: list[dict], splits: dict) -> dict:
    targets = {record["sample_id"]: record["target"] for record in records}
    support = {}
    for name, sample_ids in splits.items():
        counts = Counter(targets[sample_id] for sample_id in sample_ids)
        support[name] = {label: counts[index] for index, label in enumerate(CLASSES)}
    return support


def make_manifest(root: Path, seed: int = 42, verify_images: bool = True) -> dict:
    from sklearn.model_selection import train_test_split

    records, audit = scan_dataset(root, verify_images)
    if len(records) < 2:
        raise ValueError("At least two usable samples are required for an 80/20 split.")
    ids = [r["sample_id"] for r in records]
    # Same ratio, random_state, and lack of stratification as the public RViT loader.
    train_ids, val_ids = train_test_split(ids, test_size=0.2, random_state=seed)
    manifest = {
        "schema_version": SCHEMA_VERSION, "classes": list(CLASSES),
        "source_root_hint": str(root.resolve()), "samples": records,
        "splits": {"train": train_ids, "val": val_ids},
        "split_protocol": {"algorithm": "sklearn.model_selection.train_test_split", "seed": seed, "validation_fraction": 0.2, "stratified": False, "input_order": "natural_numeric_folder_order"},
        "label_policy": "first_comma_separated_folder_label_as_in_official_RViT",
        "audit": audit,
    }
    manifest["class_support"] = _class_support(records, manifest["splits"])
    manifest["fingerprint"] = manifest_fingerprint(manifest)
    return manifest


def make_grouped_manifest(source: dict, report: Path, seed: int = 42) -> dict:
    """Keep all samples related by decoded exact frame matches together."""
    from sklearn.model_selection import StratifiedGroupKFold

    records = source["samples"]
    ids = [record["sample_id"] for record in records]
    targets = [record["target"] for record in records]
    summary = json.loads((report / "summary.json").read_text(encoding="utf-8"))
    duplicates = json.loads((report / "cross_sample_duplicates.json").read_text(encoding="utf-8"))
    if (not isinstance(summary, dict) or not isinstance(duplicates, list)
            or summary.get("manifest_fingerprint") != source["fingerprint"]
            or summary.get("split") != "all" or summary.get("limit_samples") is not None
            or summary.get("num_samples") != len(ids)
            or summary.get("num_frames") != sum(len(record["frames"]) for record in records)
            or summary.get("cross_sample_duplicate_hashes") != len(duplicates)):
        raise ValueError("The duplicate report must cover every valid frame of the source manifest.")

    parents = {sample_id: sample_id for sample_id in ids}

    def find(sample_id):
        while sample_id != parents[sample_id]:
            parents[sample_id] = parents[parents[sample_id]]
            sample_id = parents[sample_id]
        return sample_id

    hashes = set()
    for entry in duplicates:
        if not isinstance(entry, dict):
            raise ValueError("Invalid cross-sample duplicate record.")
        sha256, peers = entry.get("decoded_sha256"), entry.get("sample_ids")
        if (not isinstance(sha256, str) or re.fullmatch(r"[0-9a-f]{64}", sha256) is None or sha256 in hashes
                or not isinstance(peers, list) or len(peers) < 2
                or any(not isinstance(peer, str) or peer not in parents for peer in peers)
                or len(set(peers)) != len(peers)):
            raise ValueError("Invalid cross-sample duplicate hash or sample IDs.")
        hashes.add(sha256)
        for peer in peers[1:]:
            first, second = sorted((find(peers[0]), find(peer)), key=int)
            parents[second] = first

    groups = [find(sample_id) for sample_id in ids]
    folds = 5
    if len(set(groups)) < folds:
        raise ValueError("A grouped 80/20 split requires at least five independent sample groups.")
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    overall = Counter(targets)
    desired_val_count = (len(ids) + folds - 1) // folds
    candidates = []
    for fold, (train, val) in enumerate(splitter.split(ids, targets, groups)):
        if not len(train) or not len(val):
            continue
        train_counts = Counter(targets[index] for index in train)
        val_counts = Counter(targets[index] for index in val)
        missing = sum(not train_counts[target] for target in overall) + sum(not val_counts[target] for target in overall)
        deviation = sum(abs(folds * val_counts[target] - total) for target, total in overall.items())
        score = (missing, abs(len(val) - desired_val_count), deviation, fold)
        candidates.append((score, train, val))
    if not candidates:
        raise ValueError("No nonempty training and validation partitions exist for these sample groups.")
    score, train, val = min(candidates, key=lambda candidate: candidate[0])
    splits = {"train": [ids[index] for index in train], "val": [ids[index] for index in val]}
    validation_ids = set(splits["val"])
    overlap = sum(0 < sum(peer in validation_ids for peer in item["sample_ids"]) < len(item["sample_ids"]) for item in duplicates)
    if overlap:
        raise RuntimeError("The grouped split separated samples that share an exact frame.")
    protocol = {
        "algorithm": "sklearn.model_selection.StratifiedGroupKFold", "seed": seed,
        "validation_fraction": 0.2, "stratified": True, "fold_index": score[-1],
        "grouping": "decoded_exact_frame_connected_components", "num_groups": len(set(groups)),
        "source_manifest_fingerprint": source["fingerprint"], "duplicate_report_digest": digest(duplicates),
        "cross_sample_duplicate_hashes": len(duplicates), "cross_split_duplicate_hashes": overlap,
    }
    manifest = {**source, "splits": splits, "split_protocol": protocol, "class_support": _class_support(records, splits)}
    manifest["fingerprint"] = manifest_fingerprint(manifest)
    return manifest


def load_manifest(path: Path) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("classes") != list(CLASSES):
        raise ValueError("Unsupported manifest schema or class order.")
    if manifest.get("fingerprint") != manifest_fingerprint(manifest):
        raise ValueError("Manifest fingerprint mismatch. Regenerate the manifest after changing data.")
    records = manifest["samples"]
    ids = [r["sample_id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate sample IDs in manifest.")
    train_ids, val_ids = manifest["splits"]["train"], manifest["splits"]["val"]
    if len(set(train_ids)) != len(train_ids) or len(set(val_ids)) != len(val_ids):
        raise ValueError("Duplicate IDs within a split.")
    if not train_ids or not val_ids or set(train_ids) & set(val_ids) or set(train_ids) | set(val_ids) != set(ids):
        raise ValueError("Splits must be nonempty, disjoint, and cover every sample.")
    for record in records:
        _, labels = parse_folder(record["folder"])
        if not record["frames"] or record["labels"] != labels or record["target"] != CLASS_TO_INDEX[labels[0]]:
            raise ValueError(f"Invalid sample record: {record['sample_id']}")
        if any(PurePosixPath(p).parent.as_posix() != record["folder"] for p in record["frames"]):
            raise ValueError("Frames must belong to their sample folder.")
    return manifest


def records_for_split(manifest: dict, split: str) -> list[dict]:
    if split == "all":
        return manifest["samples"]
    by_id = {r["sample_id"]: r for r in manifest["samples"]}
    return [by_id[sample_id] for sample_id in manifest["splits"][split]]


def sample_indices(length: int, count: int, training: bool = False, rng: random.Random | None = None) -> list[int]:
    if length < 1 or count < 1:
        raise ValueError("Sequence length and requested frame count must be positive.")
    if length <= count:
        return list(range(length))
    rng = rng or random.Random(0)
    result = []
    for index in range(count):
        start, end = index * length // count, (index + 1) * length // count
        result.append(rng.randrange(start, end) if training else (start + end - 1) // 2)
    return result
