"""Explicit training and inference routines. Nothing runs at import time."""

from __future__ import annotations

from contextlib import nullcontext
import copy
import csv
import json
import math
from pathlib import Path
import platform
import random
import sys
import time

# The server mvi environment requires PyTorch initialization before NumPy.
import torch
import numpy as np
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .common import new_output_dir, project_path, validate_training_config, write_json
from .constants import CLASSES
from .dataset import AHUDataset, collate_samples, seed_worker
from .diagnostics import write_frame_diagnostics
from .environment import package_version
from .metadata import load_manifest
from .metrics import classification_metrics, save_evaluation
from .models import build_model
from .runtime import stage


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


def make_loader(config: dict, manifest: dict, split: str, device: torch.device, training: bool = False, generator=None, frame_indices=None):
    data = config["data"]
    dataset = AHUDataset(manifest, project_path(data["root"]), split, data["num_frames"], data["image_size"], config["train"]["seed"], training=training, augmentation=data.get("augmentation"), frame_indices=frame_indices)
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
def infer(model, loader, device: torch.device, amp: bool = False, diagnostics_path: Path | None = None):
    model.eval()
    all_logits, targets, sample_ids = [], [], []
    total_loss = 0.0
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    export = diagnostics_path is not None and model.pooling.mode == "maxsoft"
    context = diagnostics_path.open("w", encoding="utf-8") if export else nullcontext(None)
    with context as diagnostic_file:
        for batch in tqdm(loader, desc="Validation", leave=False):
            frames, mask, labels = (batch[key].to(device, non_blocking=True) for key in ("frames", "mask", "targets"))
            with autocast_context(device, amp):
                result = model(frames, mask)
                logits = result["logits"]
                loss = loss_fn(logits, labels)
            if diagnostic_file is not None:
                write_frame_diagnostics(diagnostic_file, result, batch["sample_ids"], mask, batch["frame_paths"])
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


def set_training_phase(model, settings: dict, epoch: int) -> str:
    """Reapply parameter and module modes after every model.train() call."""
    policy = settings.get("encoder_policy", "full")
    model.train()
    model.encoder.requires_grad_(policy == "full")
    phase = "full_finetune"
    if policy != "full":
        model.encoder.eval()
        phase = "frozen_encoder"
    if policy == "layer4_after_warmup":
        if not hasattr(model.encoder, "layer4"):
            raise ValueError("layer4_after_warmup requires an encoder with layer4.")
        phase = "head_warmup"
        if epoch >= settings.get("warmup_epochs", 0):
            model.encoder.layer4.requires_grad_(True)
            model.encoder.layer4.train()
            phase = "layer4_finetune"
    if settings.get("freeze_batch_norm", False):
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
    return phase


def create_optimizer_and_scheduler(model, settings: dict):
    policy = settings.get("encoder_policy", "full")
    learning_rate = settings["learning_rate"]
    if policy == "full":
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=settings["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings["epochs"])
        return optimizer, scheduler

    set_training_phase(model, settings, 0)
    groups = [{"params": list(model.pooling.parameters()) + list(model.head.parameters()),
               "lr": learning_rate, "name": "head"}]
    warmup = settings.get("warmup_epochs", 0)
    if policy == "layer4_after_warmup":
        # Include future trainable parameters now so resume keeps identical groups.
        groups.append({"params": list(model.encoder.layer4.parameters()),
                       "lr": settings.get("encoder_learning_rate", learning_rate), "name": "encoder"})
    optimizer = torch.optim.AdamW(groups, lr=learning_rate, weight_decay=settings["weight_decay"])

    def cosine(epoch):
        progress = min(max((epoch - warmup) / (settings["epochs"] - warmup), 0.0), 1.0)
        return 0.5 * (1 + math.cos(math.pi * progress))

    def head_schedule(epoch):
        if epoch < warmup:
            return settings.get("warmup_learning_rate", learning_rate) / learning_rate
        return cosine(epoch)

    schedules = [head_schedule]
    if policy == "layer4_after_warmup":
        schedules.append(lambda epoch: 0.0 if epoch < warmup else cosine(epoch))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedules)
    return optimizer, scheduler


def validation_score(metrics: dict, metric: str) -> tuple:
    return metrics[metric], metrics["macro_f1"], -metrics["loss"]


def _write_training_summary(output, checkpoint, status):
    recipe = checkpoint["config"]["train"]
    metric = recipe.get("selection_metric", "top3")
    write_json(output / "training_summary.json", {
        "epoch": checkpoint["epoch"] + 1, "selection_metric": metric,
        "best_scores": checkpoint.get("best_scores", {metric: checkpoint["best_score"]}),
        "best_epochs": checkpoint.get("best_epochs", {}),
        "early_stopping_bad_epochs": checkpoint.get("early_stopping_bad_epochs", 0),
        "early_stopping_patience": recipe.get("early_stopping_patience", 0), "status": status,
    }, atomic=True)


def _restore_history(path, completed_epochs, fields):
    if not path.is_file():
        return
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    committed = {int(row["epoch"]): row for row in rows if (row.get("epoch") or "").isdigit()
                 and int(row["epoch"]) <= completed_epochs}
    if len(committed) != len(rows):
        temporary = path.with_suffix(".resume.tmp")
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(committed[epoch] for epoch in sorted(committed))
        temporary.replace(path)


def run_training(config: dict, resume: str | None = None):
    config = copy.deepcopy(config)
    validate_training_config(config)
    with stage(f"Selecting device {config['train']['device']}"):
        device = resolve_device(config["train"]["device"])
    with stage(f"Reading manifest {project_path(config['data']['manifest'])}"):
        manifest = load_manifest(project_path(config["data"]["manifest"]))
    print(f"Samples train={len(manifest['splits']['train'])}, validation={len(manifest['splits']['val'])}", flush=True)
    checkpoint = None
    if resume:
        with stage(f"Reading checkpoint {project_path(resume)}"):
            checkpoint = load_checkpoint(resume)
    if checkpoint:
        validate_checkpoint_manifest(checkpoint, manifest)
        if config["model"] != checkpoint["config"]["model"]:
            raise ValueError("Resume requires the checkpoint's model configuration.")
        previous = {key: value for key, value in checkpoint["config"]["train"].items() if key not in {"device", "output"}}
        current = {key: value for key, value in config["train"].items() if key not in {"device", "output"}}
        if current != previous or config["data"].get("augmentation") != checkpoint["config"]["data"].get("augmentation"):
            raise ValueError("Resume preserves the original training recipe and augmentation.")
    with stage("Initializing random seeds and data loaders"):
        seed_everything(config["train"]["seed"])
        generator = torch.Generator().manual_seed(config["train"]["seed"])
        train_set, train_loader = make_loader(config, manifest, "train", device, True, generator)
        _, val_loader = make_loader(config, manifest, "val", device, False)
    weights = config["model"].get("encoder_weights")
    if checkpoint:
        weights = "checkpoint configuration"
    elif not weights:
        weights = "ImageNet weights, downloaded if uncached" if config["model"]["pretrained"] else "random weights"
    with stage(f"Initializing {config['model'].get('backbone', 'resnet18')} / {config['model']['pooling']} with {weights}"):
        model = build_model(config, initialize_encoder=not bool(checkpoint))
    with stage(f"Initializing model on device {device}"):
        model = model.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    with stage("Initializing optimizer and scheduler"):
        optimizer, scheduler = create_optimizer_and_scheduler(model, config["train"])
    amp = config["train"]["amp"] and device.type == "cuda"
    scaler = create_grad_scaler(amp)
    start_epoch, best_score = 0, (-1.0, -1.0, -float("inf"))
    selection_metric = config["train"].get("selection_metric", "top3")
    patience = config["train"].get("early_stopping_patience", 0)
    best_scores = {key: best_score for key in ("top1", "top3")}
    best_epochs, bad_epochs = {}, 0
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
        best_scores.update({key: tuple(value) for key, value in checkpoint.get("best_scores", {}).items()})
        best_scores[selection_metric] = best_score
        best_epochs = dict(checkpoint.get("best_epochs", {}))
        bad_epochs = checkpoint.get("early_stopping_bad_epochs", 0)
        random.setstate(checkpoint["rng"]["python"])
        np.random.set_state(checkpoint["rng"]["numpy"])
        torch.set_rng_state(checkpoint["rng"]["torch"])
        generator.set_state(checkpoint["rng"]["loader"])
        if device.type == "cuda" and checkpoint["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state_all(checkpoint["rng"]["cuda"])
    else:
        output = new_output_dir(output)
        with stage(f"Saving experiment configuration to {output}"):
            write_json(output / "config.json", config)
            write_json(output / "manifest.json", manifest)
            write_json(output / "environment.json", {
                "python": sys.version, "platform": platform.platform(), "device": str(device), "cuda": torch.version.cuda,
                "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
                "packages": {name: package_version(name) for name in ("torch", "torchvision", "timm", "numpy", "Pillow", "PyYAML", "scikit-learn", "scikit-image", "matplotlib", "tqdm")},
            })
    if patience and bad_epochs >= patience:
        raise ValueError("Checkpoint has already reached its configured early-stopping limit.")
    if start_epoch >= config["train"]["epochs"]:
        summary_file = output / "training_summary.json"
        try:
            summary = json.loads(summary_file.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            summary = {}
        if summary.get("status") == "completed":
            raise ValueError("Checkpoint has already completed the configured epochs.")
        if not all((output / name).is_file() for name in ("best.pt", "metrics.json", "predictions.csv")):
            raise ValueError("The final checkpoint is missing its saved best model or validation results.")
        _write_training_summary(output, checkpoint, "completed")
        print(f"Recovered the completion record for epoch {start_epoch}.", flush=True)
        return
    history_path = output / "history.csv"
    fields = ["epoch", "train_loss", "val_loss", "top1", "top3", "top5", "macro_f1", "learning_rate", "seconds"]
    phased = config["train"].get("encoder_policy", "full") != "full"
    if phased:
        fields.extend(["phase", "encoder_learning_rate"])
    if checkpoint:
        _restore_history(history_path, start_epoch, fields)
    print(f"[START] Training on {device}, epochs {start_epoch + 1}-{config['train']['epochs']}, batch size {config['train']['batch_size']}", flush=True)
    for epoch in range(start_epoch, config["train"]["epochs"]):
        started = time.monotonic()
        train_set.set_epoch(epoch)
        phase = set_training_phase(model, config["train"], epoch)
        loss_sum, sample_count = 0.0, 0
        learning_rate = optimizer.param_groups[0]["lr"]
        encoder_learning_rate = next((group["lr"] for group in optimizer.param_groups if group.get("name") == "encoder"), learning_rate if not phased else 0.0)
        trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        print(f"Epoch {epoch + 1} phase={phase}, trainable={trainable}, head_lr={learning_rate:.8g}, encoder_lr={encoder_learning_rate:.8g}", flush=True)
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
        if phased:
            row.update(phase=phase, encoder_learning_rate=encoder_learning_rate)
        with history_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            if handle.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        write_json(output / "latest_metrics.json", metrics)
        score = validation_score(metrics, selection_metric)
        # Patience measures strict accuracy gains. Tie-breaks can update best.pt
        # without extending training indefinitely on unchanged Top-1/Top-3.
        bad_epochs = 0 if score[0] > best_score[0] else bad_epochs + 1
        improved = score > best_score
        improved_metrics = []
        for key in ("top1", "top3"):
            candidate = validation_score(metrics, key)
            if candidate > best_scores[key]:
                best_scores[key] = candidate
                best_epochs[key] = epoch + 1
                improved_metrics.append(key)
        if improved:
            best_score = score
            with stage(f"Saving best validation results for epoch {epoch + 1}"):
                save_evaluation(output, metrics, sample_ids, targets, logits)
        state = {
            "format_version": 1, "classes": list(CLASSES), "config": config,
            "manifest_fingerprint": manifest["fingerprint"], "epoch": epoch,
            "best_score": best_score, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "best_scores": best_scores, "best_epochs": best_epochs,
            "early_stopping_bad_epochs": bad_epochs,
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(), "loader": generator.get_state(), "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None},
        }
        with stage(f"Saving checkpoints for epoch {epoch + 1}"):
            if improved:
                atomic_checkpoint(output / "best.pt", state)
            for key in improved_metrics:
                atomic_checkpoint(output / f"best_{key}.pt", state)
            # A resumable epoch is committed only after its best-model outputs.
            atomic_checkpoint(output / "last.pt", state)
        stopped = bool(patience and bad_epochs >= patience)
        status = "early_stopped" if stopped else ("completed" if epoch + 1 == config["train"]["epochs"] else "running")
        _write_training_summary(output, state, status)
        print(f"Epoch {epoch + 1} loss={row['train_loss']:.4f}, val loss={metrics['loss']:.4f}, Top-1={metrics['top1']:.4f}, Top-3={metrics['top3']:.4f}, Macro-F1={metrics['macro_f1']:.4f}, patience={bad_epochs}/{patience}, elapsed={row['seconds']:.2f}s", flush=True)
        if stopped:
            print(f"Early stopping after {patience} epochs without higher {selection_metric} accuracy.", flush=True)
            break


def run_evaluation(checkpoint_path: str, output_path: str, split: str = "val", data_root: str | None = None, manifest_path: str | None = None, device_name: str = "auto", num_workers: int | None = None):
    with stage(f"Reading checkpoint {project_path(checkpoint_path)}"):
        checkpoint = load_checkpoint(checkpoint_path)
    config = copy.deepcopy(checkpoint["config"])
    if data_root:
        config["data"]["root"] = data_root
    manifest_file = project_path(manifest_path) if manifest_path else project_path(checkpoint_path).parent / "manifest.json"
    with stage(f"Reading manifest {manifest_file}"):
        manifest = load_manifest(manifest_file)
        validate_checkpoint_manifest(checkpoint, manifest)
    if num_workers is not None:
        config["data"]["num_workers"] = num_workers
    device = resolve_device(device_name)
    _, loader = make_loader(config, manifest, split, device)
    with stage(f"Initializing evaluation model on {device}"):
        model = model_from_checkpoint(checkpoint, device)
    output = new_output_dir(output_path)
    metrics, sample_ids, targets, logits = infer(model, loader, device, amp=False, diagnostics_path=output / "frame_diagnostics.jsonl")
    metrics["split"] = split
    metrics["checkpoint"] = str(project_path(checkpoint_path))
    metrics["manifest_fingerprint"] = manifest["fingerprint"]
    with stage(f"Saving evaluation results to {output}"):
        save_evaluation(output, metrics, sample_ids, targets, logits)
    print(f"Evaluation saved to {output}, Top-3={metrics['top3']:.4f}, Macro-F1={metrics['macro_f1']:.4f}", flush=True)
