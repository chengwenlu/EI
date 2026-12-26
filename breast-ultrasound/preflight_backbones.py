"""One real-data training batch and one validation batch per video backbone."""

import argparse
import gc
import io
import json
import os
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader, Subset

from backbone_specs import BACKBONES, OFFICIAL_FINGERPRINTS, backbone_spec
from dataset import load_datasets
from evidence_pooling import POOLING
from models import build_backbone, classifier_module
from train import create_optimizer, run_epoch, seed_everything, write_json
from training_config import training_defaults


def balanced_batch(dataset):
    indices = [next(i for i, row in enumerate(dataset.records) if row.target == label) for label in (0, 1)]
    for label in (0, 1):
        indices.append(next(i for i, row in enumerate(dataset.records) if row.target == label and i not in indices))
    return DataLoader(Subset(dataset, indices), batch_size=4, num_workers=0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--weights-manifest", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backbones", nargs="+", choices=BACKBONES, default=list(BACKBONES))
    parser.add_argument("--pooling", choices=POOLING, default="mean")
    args = parser.parse_args(argv)
    if args.pooling != "mean" and (args.backbones != ["mc3_18"] or not args.report):
        parser.error("Specify --backbones mc3_18 and a separate --report for pooling checks.")
    project = args.project_root.resolve()
    runtime = args.runtime or project / "breast-ultrasound/artifacts/backbone_v1_seed42_queue"
    runtime.mkdir(parents=True, exist_ok=True)
    weights = json.loads((args.weights_manifest or runtime / "weights.json").read_text())
    if any(name not in weights["weights"] or not Path(weights["weights"][name]["path"]).is_file()
           for name in args.backbones):
        raise ValueError("The selected models' official weights are not ready.")
    report_path = args.report or runtime / "preflight.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_HOME", str(project / "breast-ultrasound/artifacts/torch"))
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("Run this brief full-size memory check on the training GPU.")
    data = {}
    report = {"status": "running", "checks": [], "data_fingerprints": {}}
    for name, folder in (("whbus", "WHBUS"), ("miccai-buv", "MICCAI-BUV/extracted")):
        training, validation, audit = load_datasets(name, project / "dataset" / folder, num_frames=16, image_size=224,
                                                   augmentation=training_defaults(name, "backbone_v1")["augmentation"])
        if audit["fingerprint"] != OFFICIAL_FINGERPRINTS[name]:
            raise ValueError(f"Official split/frame manifest differs: {name}")
        data[name] = training, validation
        report["data_fingerprints"][name] = audit["fingerprint"]
    for name in args.backbones:
        started = time.monotonic()
        config = training_defaults("whbus", "backbone_v1")
        config.update(backbone=name, pooling=args.pooling)
        norm = backbone_spec(name)["normalization"]
        for split in [split for pair in data.values() for split in pair]:
            split.mean = torch.tensor(norm["mean"]).view(3, 1, 1, 1)
            split.std = torch.tensor(norm["std"]).view(3, 1, 1, 1)
        seed_everything(42)
        model = build_backbone(name, weights_path=weights["weights"][name]["path"],
                               dropout=config["dropout"], num_frames=16, pooling=args.pooling).to(device)
        optimizer = create_optimizer(model, config)
        # A one-batch check has no calibration batches for GradScaler's default 65536 scale.
        # Use a conservative check-only scale; formal training keeps its normal adaptive scaler.
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
        else:
            scaler = torch.cuda.amp.GradScaler(init_scale=1024.0)
        torch.cuda.reset_peak_memory_stats(device)
        training_metrics, _ = run_epoch(model, balanced_batch(data["whbus"][0]), device, optimizer, scaler,
                                        label_smoothing=config["label_smoothing"], gradient_clip_norm=1.0)
        if not any(parameter.grad is not None for parameter in classifier_module(model).parameters()):
            raise ValueError(f"Classifier received no gradient: {name}")
        if any(not torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None):
            raise ValueError(f"A non-finite gradient was produced: {name}")
        if args.pooling != "mean":
            for branch in model.avgpool[0].children():
                grad = branch.score.weight.grad
                if grad is None or not torch.count_nonzero(grad):
                    raise ValueError(f"No pooling score gradient: {type(branch).__name__}")
        validation_metrics, rows = run_epoch(model, balanced_batch(data["miccai-buv"][1]), device)
        # Small serialization check; the common trainer's interrupted-resume path is tested separately.
        head = {key: value.detach().cpu() for key, value in classifier_module(model).state_dict().items()}
        buffer = io.BytesIO()
        torch.save(head, buffer)
        buffer.seek(0)
        restored = torch.load(buffer, weights_only=True)
        if any(not torch.equal(restored[key], value) for key, value in head.items()):
            raise ValueError(f"Head checkpoint round-trip failed: {name}")
        report["checks"].append({"backbone": name, "pooling": args.pooling, "status": "passed", "batch_size": 4,
                                 "input_shape": [4, 3, 16, 224, 224], "train_loss": training_metrics["loss"],
                                 "validation_loss": validation_metrics["loss"], "validation_predictions": len(rows),
                                 "parameters": sum(parameter.numel() for parameter in model.parameters()),
                                 "amp_initial_scale": 1024.0, "amp_scale_after_step": scaler.get_scale(),
                                 "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                                 "seconds": time.monotonic() - started})
        write_json(report_path, report)
        print(json.dumps(report["checks"][-1]), flush=True)
        del model, optimizer, scaler, head, restored, buffer
        gc.collect()
        torch.cuda.empty_cache()
    report["status"] = "passed"
    write_json(report_path, report)


if __name__ == "__main__":
    main()
