"""Explicit training and inference routines. Nothing runs at import time."""

from __future__ import annotations

from contextlib import nullcontext
import copy
import csv
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .common import new_output_dir, project_path, write_json
from .constants import CLASSES
from .dataset import AHUDataset, collate_samples, seed_worker
from .environment import package_version
from .metadata import load_manifest
from .metrics import classification_metrics, save_evaluation
from .models import build_model


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install a matching PyTorch build or use --device cpu.")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Supported devices are cpu, cuda, cuda:N, and auto.")
    return device


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_loader(config: dict, manifest: dict, split: str, device: torch.device, training: bool = False, generator=None):
    data = config["data"]
    dataset = AHUDataset(manifest, project_path(data["root"]), split, data["num_frames"], data["image_size"], config["train"]["seed"], training=training)
    loader = DataLoader(dataset, batch_size=config["train"]["batch_size"], shuffle=training, generator=generator,
                        num_workers=data["num_workers"], pin_memory=device.type == "cuda", drop_last=False,
                        collate_fn=collate_samples, worker_init_fn=seed_worker, persistent_workers=False)
    return dataset, loader


def autocast_context(device: torch.device, enabled: bool):
    return torch.autocast(device_type="cuda", dtype=torch.float16) if enabled and device.type == "cuda" else nullcontext()


def create_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.inference_mode()
def infer(model, loader, device: torch.device, amp: bool = False):
    model.eval()
    all_logits, targets, sample_ids = [], [], []
    total_loss = 0.0
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    for batch in tqdm(loader, desc="Validation", leave=False):
        frames, mask, labels = (batch[key].to(device, non_blocking=True) for key in ("frames", "mask", "targets"))
        with autocast_context(device, amp):
            logits = model(frames, mask)["logits"]
            loss = loss_fn(logits, labels)
        total_loss += loss.item()
        all_logits.append(logits.float().cpu().numpy())
        targets.extend(batch["targets"].tolist())
        sample_ids.extend(batch["sample_ids"])
    if not targets:
        raise ValueError("Cannot evaluate an empty split.")
    logits = np.concatenate(all_logits)
    metrics = classification_metrics(targets, logits)
    metrics["loss"] = total_loss / len(targets)
    return metrics, sample_ids, targets, logits


def load_checkpoint(path: str | Path) -> dict:
    checkpoint = torch.load(project_path(path), map_location="cpu", weights_only=False)
    if checkpoint.get("format_version") != 1 or checkpoint.get("classes") != list(CLASSES):
        raise ValueError("Unsupported checkpoint format or class order.")
    return checkpoint


def validate_checkpoint_manifest(checkpoint: dict, manifest: dict):
    if checkpoint["manifest_fingerprint"] != manifest["fingerprint"]:
        raise ValueError("Checkpoint and manifest differ. Use the original saved split manifest.")


def model_from_checkpoint(checkpoint: dict, device: torch.device):
    # Checkpoint evaluation never downloads ImageNet initialization weights.
    model = build_model(checkpoint["config"], initialize_encoder=False)
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


def atomic_checkpoint(path: Path, checkpoint: dict):
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def run_training(config: dict, resume: str | None = None):
    config = copy.deepcopy(config)
    device = resolve_device(config["train"]["device"])
    manifest = load_manifest(project_path(config["data"]["manifest"]))
    checkpoint = load_checkpoint(resume) if resume else None
    if checkpoint:
        validate_checkpoint_manifest(checkpoint, manifest)
        if config["model"] != checkpoint["config"]["model"]:
            raise ValueError("Resume requires the checkpoint's model configuration.")
    seed_everything(config["train"]["seed"])
    generator = torch.Generator().manual_seed(config["train"]["seed"])
    train_set, train_loader = make_loader(config, manifest, "train", device, True, generator)
    _, val_loader = make_loader(config, manifest, "val", device, False)
    model = build_model(config, initialize_encoder=not bool(checkpoint)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["train"]["learning_rate"], weight_decay=config["train"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["train"]["epochs"])
    amp = config["train"]["amp"] and device.type == "cuda"
    scaler = create_grad_scaler(amp)
    start_epoch, best_score = 0, (-1.0, -1.0, -float("inf"))
    output = project_path(config["train"]["output"])
    if checkpoint:
        if config["train"]["epochs"] != checkpoint["config"]["train"]["epochs"]:
            raise ValueError("Resume preserves the original total epochs and cosine schedule.")
        if output.resolve() != project_path(resume).parent.resolve():
            raise ValueError("Resume must write to the checkpoint's existing run directory.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch, best_score = checkpoint["epoch"] + 1, tuple(checkpoint["best_score"])
        random.setstate(checkpoint["rng"]["python"])
        np.random.set_state(checkpoint["rng"]["numpy"])
        torch.set_rng_state(checkpoint["rng"]["torch"])
        generator.set_state(checkpoint["rng"]["loader"])
        if device.type == "cuda" and checkpoint["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state_all(checkpoint["rng"]["cuda"])
    else:
        output = new_output_dir(output)
        write_json(output / "config.json", config)
        write_json(output / "manifest.json", manifest)
        write_json(output / "environment.json", {
            "python": sys.version, "platform": platform.platform(), "device": str(device), "cuda": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
            "packages": {name: package_version(name) for name in ("torch", "torchvision", "numpy", "Pillow", "PyYAML", "scikit-learn", "scikit-image", "matplotlib", "tqdm")},
        })
    if start_epoch >= config["train"]["epochs"]:
        raise ValueError("Checkpoint has already completed the configured epochs.")
    history_path = output / "history.csv"
    fields = ["epoch", "train_loss", "val_loss", "top1", "top3", "top5", "macro_f1", "learning_rate", "seconds"]
    for epoch in range(start_epoch, config["train"]["epochs"]):
        started = time.monotonic()
        train_set.set_epoch(epoch)
        model.train()
        loss_sum, sample_count = 0.0, 0
        learning_rate = optimizer.param_groups[0]["lr"]
        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config['train']['epochs']}"):
            frames, mask, labels = (batch[key].to(device, non_blocking=True) for key in ("frames", "mask", "targets"))
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, amp):
                logits = model(frames, mask)["logits"]
                loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss.")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * len(labels)
            sample_count += len(labels)
        metrics, sample_ids, targets, logits = infer(model, val_loader, device, amp)
        scheduler.step()
        row = {"epoch": epoch + 1, "train_loss": loss_sum / sample_count, "val_loss": metrics["loss"],
               **{key: metrics[key] for key in ("top1", "top3", "top5", "macro_f1")}, "learning_rate": learning_rate, "seconds": time.monotonic() - started}
        with history_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            if handle.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        write_json(output / "latest_metrics.json", metrics)
        score = (metrics["top3"], metrics["macro_f1"], -metrics["loss"])
        improved = score > best_score
        if improved:
            best_score = score
            save_evaluation(output, metrics, sample_ids, targets, logits)
        state = {
            "format_version": 1, "classes": list(CLASSES), "config": config,
            "manifest_fingerprint": manifest["fingerprint"], "epoch": epoch,
            "best_score": best_score, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(), "loader": generator.get_state(), "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None},
        }
        atomic_checkpoint(output / "last.pt", state)
        if improved:
            atomic_checkpoint(output / "best.pt", state)
        print(f"Epoch {epoch + 1}: loss={row['train_loss']:.4f}, val Top-3={metrics['top3']:.4f}, Macro-F1={metrics['macro_f1']:.4f}")


def run_evaluation(checkpoint_path: str, output_path: str, split: str = "val", data_root: str | None = None, manifest_path: str | None = None, device_name: str = "auto", num_workers: int | None = None):
    checkpoint = load_checkpoint(checkpoint_path)
    config = copy.deepcopy(checkpoint["config"])
    if data_root:
        config["data"]["root"] = data_root
    manifest_file = project_path(manifest_path) if manifest_path else project_path(checkpoint_path).parent / "manifest.json"
    manifest = load_manifest(manifest_file)
    validate_checkpoint_manifest(checkpoint, manifest)
    if num_workers is not None:
        config["data"]["num_workers"] = num_workers
    device = resolve_device(device_name)
    _, loader = make_loader(config, manifest, split, device)
    model = model_from_checkpoint(checkpoint, device)
    output = new_output_dir(output_path)
    metrics, sample_ids, targets, logits = infer(model, loader, device, amp=False)
    metrics["split"] = split
    metrics["checkpoint"] = str(project_path(checkpoint_path))
    metrics["manifest_fingerprint"] = manifest["fingerprint"]
    save_evaluation(output, metrics, sample_ids, targets, logits)
    print(f"Evaluation saved to {output}; Top-3={metrics['top3']:.4f}, Macro-F1={metrics['macro_f1']:.4f}")
