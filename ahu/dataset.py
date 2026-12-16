"""Masked frame bags loaded directly from the processed JPG data."""

from __future__ import annotations

from pathlib import Path
import random

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms.functional import normalize, pil_to_tensor

from .common import stable_seed
from .metadata import frame_path, records_for_split, sample_indices

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class AHUDataset(Dataset):
    def __init__(self, manifest: dict, root: Path, split: str, num_frames: int = 8, image_size: int = 224, seed: int = 42, training: bool | None = None):
        if num_frames < 1 or image_size < 1:
            raise ValueError("num_frames and image_size must be positive.")
        self.records = records_for_split(manifest, split)
        self.root, self.split = root, split
        self.num_frames, self.image_size, self.seed = num_frames, image_size, seed
        self.training = split == "train" if training is None else training
        self.epoch = 0

    def __len__(self):
        return len(self.records)

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        rng = random.Random(stable_seed(self.seed, f"{self.epoch}:{record['sample_id']}"))
        indices = sample_indices(len(record["frames"]), self.num_frames, self.training, rng)
        selected = [record["frames"][i] for i in indices]
        frames = torch.zeros(self.num_frames, 3, self.image_size, self.image_size)
        mask = torch.zeros(self.num_frames, dtype=torch.bool)
        for position, relative in enumerate(selected):
            path = frame_path(self.root, relative)
            try:
                with Image.open(path) as source:
                    image = source.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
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
