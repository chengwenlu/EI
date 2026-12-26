"""Reproduce the aggregate training-set observations behind the pooling study."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from backbone_specs import OFFICIAL_FINGERPRINTS
from dataset import load_datasets, relative_source_path, sample_indices
from models import build_backbone
from run_backbone_queue import make_plan


def quartiles(values):
    return np.round(np.percentile(values, [25, 50, 75]), 5).tolist()


def box_statistics(annotation, records):
    data = json.loads(Path(annotation).read_text(encoding="utf-8-sig"))
    images = {image["id"]: image for image in data["images"]}
    videos = {record.sample_id for record in records}
    ratios = defaultdict(list)
    for instance in data["annotations"]:
        image = images[instance["image_id"]]
        name = relative_source_path(image["file_name"], "rawframes").parent.as_posix()
        if name in videos and instance.get("bbox"):
            _, _, width, height = instance["bbox"]
            if width > 0 and height > 0:
                ratios[name].append(width * height / (image["width"] * image["height"]))
    return {"videos_with_boxes": len(ratios), "boxes": sum(map(len, ratios.values())),
            "per_video_median_area_fraction_quartiles": quartiles([np.median(v) for v in ratios.values()])}


@torch.inference_mode()
def probe(job, device):
    name = job["dataset"]
    checkpoint = torch.load(Path(job["output"]) / "best.pt", map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    training, _, audit = load_datasets(name, job["data_root"], 16, 224, normalization=config["normalization"])
    if not audit["fingerprint"] == checkpoint["data_fingerprint"] == OFFICIAL_FINGERPRINTS[name]:
        raise ValueError("Expected the audited official split and the corresponding baseline.")
    training.training = False  # Same train videos, deterministic segment midpoints, no augmentation.
    model = build_backbone("mc3_18", weights="none", dropout=0.3)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    features = torch.nn.Sequential(model.stem, model.layer1, model.layer2, model.layer3, model.layer4)
    t = torch.arange(16, device=device)
    distance = (t[:, None] - t[None, :]).abs()
    near, far, mixed = [], [], 0
    for batch in DataLoader(training, batch_size=4, shuffle=False, num_workers=2):
        z = features(batch["video"].to(device)).mean((-1, -2)).transpose(1, 2)
        logits = model.fc(z)
        margin = logits[:, :, 1] - logits[:, :, 0]
        mixed += int(((margin.min(1).values < 0) & (margin.max(1).values > 0)).sum())
        unit = torch.nn.functional.normalize(z, dim=-1)
        sim = unit @ unit.transpose(1, 2)
        near.extend(sim[:, distance == 1].mean(1).tolist())
        far.extend(sim[:, distance >= 8].mean(1).tolist())
    result = dict(dataset=name, train_videos=len(training), baseline_epoch=checkpoint["epoch"],
                  repeated_indices=sum(len(set(sample_indices(len(r.frames), 16))) < 16 for r in training.records),
                  near_cosine_quartiles=quartiles(near), far_cosine_quartiles=quartiles(far),
                  near_gt_far=sum(a > b for a, b in zip(near, far)), mixed_sign=mixed)
    if name == "miccai-buv":
        result.update(box_statistics(audit["annotation_files"]["train"], training.records))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    for baseline in make_plan(args.project_root, backbones=("mc3_18",)):
        print(json.dumps(probe(baseline, torch.device(args.device))), flush=True)
