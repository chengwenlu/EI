"""Video classification loaders for the official MICCAI-BUV and WHBUS splits."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import random
import re
from typing import Tuple

import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor

from training_config import LEGACY_AUGMENTATION


CLASSES = ("benign", "malignant")
DATASET_FOLDERS = {"miccai-buv": "MICCAI-BUV", "whbus": "WHBUS"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}
KINETICS_MEAN = (0.43216, 0.394666, 0.37645)
KINETICS_STD = (0.22803, 0.22145, 0.216989)
# Corrections published in the CVA-Net README on 2023-03-25.
MICCAI_DUPLICATE = "benign/x66ef02e7f1b9a0ef"
MICCAI_MALIGNANT_VIDEOS = {
    "x63c9ba1377f35bf6", "x5a1c46ec6377e946",
    "2390fbea047347b", "7a39ab5d4970bf89",
}
MICCAI_ANNOTATION_PAIRS = (
    ("imagenet_vid_train_15frames.json", "imagenet_vid_val.json"),
    ("train.json", "val.json"),
)


@dataclass(frozen=True)
class VideoRecord:
    sample_id: str
    target: int
    frames: Tuple[str, ...]


def natural_key(value):
    return tuple(int(part) if part.isdigit() else part.casefold()
                 for part in re.split(r"(\d+)", str(value)))


def relative_source_path(value, marker):
    """Map publisher paths to the frame root without retaining machine prefixes."""
    parts = PurePosixPath(str(value).replace("\\", "/")).parts
    if marker in parts:
        parts = parts[parts.index(marker) + 1:]
    elif parts and parts[0].lower() not in CLASSES:
        raise ValueError(f"Expected '{marker}/benign/...' or '{marker}/malignant/...': {value}")
    if not parts or ".." in parts or parts[0].lower() not in CLASSES:
        raise ValueError(f"Invalid dataset path: {value}")
    return Path(*parts)


def frame_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Frame path leaves the data directory: {relative}") from exc
    return path


def video_frames(root, relative):
    directory = frame_path(root, relative)
    if not directory.is_dir():
        raise FileNotFoundError(f"Extracted video directory is missing: {directory}")
    files = sorted((path for path in directory.iterdir()
                    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
                   key=lambda path: natural_key(path.name))
    if not files:
        raise ValueError(f"Video contains no image frames: {directory}")
    return tuple(path.relative_to(root).as_posix() for path in files)


def miccai_annotation_paths(root):
    """Resolve one complete published or legacy annotation pair without mixing them."""
    root = Path(root)
    matches = [{"train": root / train, "val": root / val}
               for train, val in MICCAI_ANNOTATION_PAIRS
               if (root / train).is_file() and (root / val).is_file()]
    if len(matches) > 1:
        raise ValueError(f"Multiple MICCAI-BUV annotation pairs in {root}. "
                         "Keep one annotation pair per data directory.")
    return matches[0] if matches else None


def miccai_root(root):
    """Accept a download directory, extracted/ or a nested annotation directory."""
    root = Path(root).resolve()
    if miccai_annotation_paths(root):
        return root
    candidates = sorted({path.parent for train, _ in MICCAI_ANNOTATION_PAIRS
                         for path in root.rglob(train) if miccai_annotation_paths(path.parent)})
    if len(candidates) != 1:
        pairs = " or ".join(f"{train} + {val}" for train, val in MICCAI_ANNOTATION_PAIRS)
        raise ValueError(f"Expected one extracted MICCAI-BUV directory containing {pairs} under {root}; "
                         f"found {len(candidates)}. Set --data-root to that annotation directory.")
    return candidates[0]


def read_miccai_split(root, split, frames_root=None):
    root = Path(root)
    frames_root = Path(frames_root).resolve() if frames_root else (root / "rawframes").resolve()
    annotations = miccai_annotation_paths(root)
    if annotations is None:
        raise ValueError(f"No complete MICCAI-BUV annotation pair in {root}")
    annotation = annotations[split]
    data = json.loads(annotation.read_text(encoding="utf-8-sig"))
    images = data.get("images")
    if not isinstance(images, list) or not images:
        raise ValueError(f"Expected a nonempty COCO images list in {annotation}")
    videos = {}
    for image in images:
        if not isinstance(image, dict) or not isinstance(image.get("file_name"), str):
            raise ValueError(f"Expected a file_name string for every image in {annotation}")
        relative = relative_source_path(image["file_name"], "rawframes")
        if len(relative.parts) < 3:
            raise ValueError(f"Expected a class/video/frame path in {annotation}: {relative}")
        videos.setdefault(relative.parent.as_posix(), set()).add(relative.as_posix())
    records, excluded, relabeled = [], [], []
    for name in sorted(videos, key=natural_key):
        if name == MICCAI_DUPLICATE:
            excluded.append(name)
            continue
        relative = Path(name)
        target = CLASSES.index(relative.parts[0].lower())
        if relative.name in MICCAI_MALIGNANT_VIDEOS and target != 1:
            target = 1
            relabeled.append(name)
        frames = video_frames(frames_root, relative)
        if not videos[name].issubset(set(frames)):
            raise FileNotFoundError(f"Some annotated frames are missing from {frames_root / relative}")
        records.append(VideoRecord(name, target, frames))
    return frames_root, records, {"excluded_duplicate": excluded, "relabeled_malignant": relabeled}


def read_whbus_split(root, split, frames_root=None):
    root = Path(root).resolve()
    if frames_root is None:
        frames_root = root / "buvimgs" if (root / "buvimgs").is_dir() else root
    frames_root = Path(frames_root).resolve()
    listing = root / f"tsm_{split}.txt"
    records, seen = [], set()
    for number, line in enumerate(listing.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.rsplit(None, 2)
        if len(fields) != 3:
            raise ValueError(f"Expected video_directory frame_count label at {listing}:{number}")
        source, count, label = fields
        count, target = int(count), int(label)
        relative = relative_source_path(source, "buvimgs")
        sample_id = relative.as_posix()
        if count < 1 or target not in (0, 1) or len(relative.parts) < 2:
            raise ValueError(f"Invalid frame count, class or video path at {listing}:{number}")
        if CLASSES.index(relative.parts[0].lower()) != target:
            raise ValueError(f"Folder and label disagree at {listing}:{number}")
        if sample_id in seen:
            raise ValueError(f"Video occurs twice in {listing}: {sample_id}")
        seen.add(sample_id)
        frames = video_frames(frames_root, relative)
        if len(frames) != count:
            raise ValueError(f"Frame count differs for {sample_id}: list={count}, extracted={len(frames)}")
        records.append(VideoRecord(sample_id, target, frames))
    return frames_root, records, {}


def sample_indices(length, num_frames, rng=None):
    if length < 1 or num_frames < 1:
        raise ValueError("Video length and sampled frame count must be positive.")
    indices = []
    for position in range(num_frames):
        start = position * length // num_frames
        end = max(start + 1, (position + 1) * length // num_frames)
        index = rng.randrange(start, end) if rng is not None else (start + end - 1) // 2
        indices.append(index)
    return indices


class BreastVideoDataset(Dataset):
    """One ordered RGB clip [C,T,H,W] and one binary target per video."""

    def __init__(self, frames_root, records, num_frames=16, image_size=112, training=False, seed=42,
                 augmentation=None, normalization=None):
        if num_frames < 1 or image_size < 1 or not records:
            raise ValueError("Each split must contain videos; num_frames and image_size must be positive.")
        self.frames_root = Path(frames_root).resolve()
        self.records = tuple(records)
        self.num_frames = num_frames
        self.image_size = image_size
        self.training = training
        self.seed = seed
        self.epoch = 0
        self.augmentation = dict(LEGACY_AUGMENTATION)
        if augmentation is not None:
            if set(augmentation) - set(self.augmentation):
                raise ValueError("Unknown video augmentation setting.")
            self.augmentation.update(augmentation)
        aug = self.augmentation
        if (not 0 <= aug["horizontal_flip"] <= 1 or not 0 <= aug["brightness"] < 1
                or not 0 <= aug["contrast"] < 1 or not 0 <= aug["rotation_degrees"] <= 30
                or not 0 < aug["crop_scale_min"] <= 1):
            raise ValueError("Invalid video augmentation setting.")
        normalization = normalization or {"mean": KINETICS_MEAN, "std": KINETICS_STD}
        mean, std = normalization["mean"], normalization["std"]
        if (len(mean) != 3 or len(std) != 3 or not all(math.isfinite(value) for value in (*mean, *std))
                or min(std) <= 0):
            raise ValueError("Normalization requires three finite means and positive standard deviations.")
        self.mean = torch.tensor(mean).view(3, 1, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1, 1)

    def __len__(self):
        return len(self.records)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, index):
        record = self.records[index]
        rng = random.Random(f"{self.seed}:{self.epoch}:{record.sample_id}")
        indices = sample_indices(len(record.frames), self.num_frames, rng if self.training else None)
        aug = self.augmentation
        flip = self.training and rng.random() < aug["horizontal_flip"]
        brightness = rng.uniform(1 - aug["brightness"], 1 + aug["brightness"]) if self.training else 1.0
        contrast = rng.uniform(1 - aug["contrast"], 1 + aug["contrast"]) if self.training else 1.0
        angle = rng.uniform(-aug["rotation_degrees"], aug["rotation_degrees"]) if self.training and aug["rotation_degrees"] else 0.0
        crop = None
        if self.training and aug["crop_scale_min"] < 1:
            side = max(1, round(self.image_size * rng.uniform(aug["crop_scale_min"], 1.0) ** 0.5))
            left = rng.randrange(self.image_size - side + 1)
            top = rng.randrange(self.image_size - side + 1)
            crop = (left, top, left + side, top + side)
        frames = []
        for frame_index in indices:
            path = frame_path(self.frames_root, record.frames[frame_index])
            with Image.open(path) as source:
                image = source.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            if flip:
                image = ImageOps.mirror(image)
            if angle:
                image = image.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
            if crop is not None:
                image = image.crop(crop).resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            if self.training:
                image = ImageEnhance.Brightness(image).enhance(brightness)
                image = ImageEnhance.Contrast(image).enhance(contrast)
            frames.append(pil_to_tensor(image).float().div_(255.0))
        video = torch.stack(frames, dim=1)
        video = (video - self.mean) / self.std
        return {"video": video, "target": record.target, "sample_id": record.sample_id}


def load_datasets(name, root, num_frames=16, image_size=112, seed=42, frames_root=None, augmentation=None,
                  normalization=None):
    if name not in DATASET_FOLDERS:
        raise ValueError(f"Unsupported dataset: {name}")
    root = miccai_root(root) if name == "miccai-buv" else Path(root).resolve()
    read_split = read_miccai_split if name == "miccai-buv" else read_whbus_split
    datasets, changes = {}, {}
    for split in ("train", "val"):
        frame_root, records, audit = read_split(root, split, frames_root)
        datasets[split] = BreastVideoDataset(frame_root, records, num_frames, image_size, split == "train", seed,
                                           augmentation if split == "train" else None, normalization)
        changes[split] = audit
    overlap = {row.sample_id for row in datasets["train"].records} & {row.sample_id for row in datasets["val"].records}
    if overlap:
        raise ValueError(f"Videos occur in both official splits: {sorted(overlap)}")
    fields = split_audit_fields(name, {split: dataset.records for split, dataset in datasets.items()})
    known_patient = {split: sorted({Path(record.sample_id).name for record in dataset.records}
                                  & MICCAI_MALIGNANT_VIDEOS) for split, dataset in datasets.items()}
    audit = {"dataset": name, "root": str(root), "classes": list(CLASSES), "corrections": changes,
             "known_same_patient_videos": known_patient if name == "miccai-buv" else {}, **fields}
    if name == "miccai-buv":
        audit["annotation_files"] = {split: str(path) for split, path in miccai_annotation_paths(root).items()}
    return datasets["train"], datasets["val"], audit


def split_audit_fields(name, records_by_split):
    manifest = {"dataset": name, "classes": list(CLASSES), "splits": {
        split: [asdict(record) for record in records] for split, records in records_by_split.items()}}
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("utf-8")).hexdigest()
    counts = {split: {label: sum(record.target == index for record in records)
                      for index, label in enumerate(CLASSES)} for split, records in records_by_split.items()}
    return {"class_counts": counts, "fingerprint": fingerprint, "manifest": manifest}
