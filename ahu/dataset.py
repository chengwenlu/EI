"""Masked frame bags loaded directly from the processed JPG data."""

from __future__ import annotations

from pathlib import Path
import random

from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset
from torchvision.transforms.functional import normalize, pil_to_tensor

from .common import stable_seed, validate_augmentation
from .metadata import frame_path, records_for_split, sample_indices

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class AHUDataset(Dataset):
    def __init__(self, manifest: dict, root: Path, split: str, num_frames: int = 8, image_size: int = 224, seed: int = 42, training: bool | None = None, augmentation: dict | None = None, frame_indices: dict | None = None):
        if num_frames < 1 or image_size < 1:
            raise ValueError("num_frames and image_size must be positive.")
        self.records = records_for_split(manifest, split)
        self.root, self.split = root, split
        self.num_frames, self.image_size, self.seed = num_frames, image_size, seed
        self.training = split == "train" if training is None else training
        validate_augmentation(augmentation)
        self.augmentation = dict(augmentation or {})
        self.frame_indices = frame_indices
        if frame_indices is not None:
            if self.training or not set(frame_indices) <= {record["sample_id"] for record in self.records}:
                raise ValueError("Fixed frame selections are for evaluation and must belong to the requested split.")
            self.records = [record for record in self.records if record["sample_id"] in frame_indices]
            for record in self.records:
                indices = frame_indices[record["sample_id"]]
                if (len(indices) != num_frames or any(type(index) is not int for index in indices)
                        or list(indices) != sorted(set(indices)) or indices[0] < 0 or indices[-1] >= len(record["frames"])):
                    raise ValueError(f"Invalid fixed frame indices for sample {record['sample_id']}.")
        self.epoch = 0

    def __len__(self):
        return len(self.records)

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        if self.frame_indices is None:
            rng = random.Random(stable_seed(self.seed, f"{self.epoch}:{record['sample_id']}"))
            indices = sample_indices(len(record["frames"]), self.num_frames, self.training, rng)
        else:
            indices = self.frame_indices[record["sample_id"]]
        selected = [record["frames"][i] for i in indices]
        # A separate RNG preserves temporal sampling when augmentation is enabled.
        transform = None
        if self.training and self.augmentation.get("enabled", False):
            augment_rng = random.Random(stable_seed(self.seed, f"augmentation:{self.epoch}:{record['sample_id']}"))
            rotation = self.augmentation.get("rotation_degrees", 5.0)
            brightness = self.augmentation.get("brightness", 0.1)
            contrast = self.augmentation.get("contrast", 0.1)
            transform = (augment_rng.uniform(-rotation, rotation),
                         augment_rng.uniform(1 - brightness, 1 + brightness),
                         augment_rng.uniform(1 - contrast, 1 + contrast))
        frames = torch.zeros(self.num_frames, 3, self.image_size, self.image_size)
        mask = torch.zeros(self.num_frames, dtype=torch.bool)
        for position, relative in enumerate(selected):
            path = frame_path(self.root, relative)
            try:
                with Image.open(path) as source:
                    image = source.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
                    if transform is not None:
                        angle, brightness, contrast = transform
                        image = image.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
                        image = ImageEnhance.Brightness(image).enhance(brightness)
                        image = ImageEnhance.Contrast(image).enhance(contrast)
                    tensor = pil_to_tensor(image).float().div_(255.0)
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"Cannot read {path}. Re-index data to record corrupt frames.") from exc
            frames[position] = normalize(tensor, IMAGENET_MEAN, IMAGENET_STD)
            mask[position] = True
        return {"frames": frames, "mask": mask, "target": record["target"], "sample_id": record["sample_id"], "frame_paths": selected}


def collate_samples(samples: list[dict]) -> dict:
    return {
        "frames": torch.stack([s["frames"] for s in samples]),
        "mask": torch.stack([s["mask"] for s in samples]),
        "targets": torch.tensor([s["target"] for s in samples], dtype=torch.long),
        "sample_ids": [s["sample_id"] for s in samples],
        "frame_paths": [s["frame_paths"] for s in samples],
    }


def seed_worker(worker_id: int):
    # The frame selection itself is deterministic per sample and epoch.
    import numpy as np

    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)
