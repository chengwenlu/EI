"""Train a two-class R3D-18 baseline on either breast ultrasound video dataset."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import csv
import json
import math
from pathlib import Path
import random
import sys
import time

import torch
from torch import nn
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from tqdm import tqdm

from dataset import CLASSES, DATASET_FOLDERS, load_datasets
from models import build_resnet3d


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


@contextmanager
def output_lock(output, lock_name=".run.lock"):
    output.mkdir(parents=True, exist_ok=True)
    with (output / lock_name).open("a+b") as handle:
        try:
            if sys.platform == "win32":
                import msvcrt

                if handle.tell() == 0:
                    handle.write(b"\0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another training process holds {output}") from exc
        yield


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def make_loader(dataset, config, training, epoch):
    dataset.set_epoch(epoch)
    generator = torch.Generator().manual_seed(config["seed"] + epoch)
    return DataLoader(dataset, batch_size=config["batch_size"], shuffle=training,
                      num_workers=config["num_workers"], pin_memory=config["device"].startswith("cuda"),
                      generator=generator, worker_init_fn=seed_worker, drop_last=False)


def binary_metrics(targets, probabilities, loss):
    targets = np.asarray(targets, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = probabilities.argmax(axis=1)
    matrix = confusion_matrix(targets, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    sensitivity = float(tp / (tp + fn)) if tp + fn else None
    specificity = float(tn / (tn + fp)) if tn + fp else None
    recalls = [value for value in (specificity, sensitivity) if value is not None]
    auc = float(roc_auc_score(targets, probabilities[:, 1])) if len(np.unique(targets)) == 2 else None
    return {"loss": loss, "accuracy": float(np.mean(targets == predictions)), "auc": auc,
            "macro_f1": float(f1_score(targets, predictions, labels=[0, 1], average="macro", zero_division=0)),
            "balanced_accuracy": float(np.mean(recalls)), "sensitivity": sensitivity,
            "specificity": specificity, "confusion_matrix": matrix.tolist(), "videos": len(targets)}


def autocast_context(device, enabled):
    return torch.autocast(device_type="cuda", dtype=torch.float16) if enabled and device.type == "cuda" else nullcontext()


def create_scaler(enabled):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def run_epoch(model, loader, device, optimizer=None, scaler=None, amp=True):
    training = optimizer is not None
    model.train(training)
    loss_function = nn.CrossEntropyLoss()
    total_loss, targets, probabilities, sample_ids = 0.0, [], [], []
    progress = tqdm(loader, desc="Train" if training else "Val", leave=False, disable=not sys.stderr.isatty())
    for batch in progress:
        videos = batch["video"].to(device, non_blocking=True)
        labels = batch["target"].to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with autocast_context(device, training and amp):
                logits = model(videos)
                loss = loss_function(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError("A non-finite loss was produced.")
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        total_loss += float(loss.detach()) * len(labels)
        targets.extend(labels.cpu().tolist())
        probabilities.extend(logits.detach().float().softmax(dim=1).cpu().tolist())
        sample_ids.extend(batch["sample_id"])
    if not targets:
        raise ValueError("The data loader produced no videos.")
    metrics = binary_metrics(targets, probabilities, total_loss / len(targets))
    rows = [{"sample_id": name, "target": target, "prediction": int(np.argmax(scores)),
             "p_benign": scores[0], "p_malignant": scores[1]}
            for name, target, scores in zip(sample_ids, targets, probabilities)]
    return metrics, rows


def write_csv(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def selection_score(metrics, metric):
    primary = metrics[metric] if metrics[metric] is not None else -1.0
    return primary, metrics["macro_f1"], -metrics["loss"]


def restore_random_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_derived_outputs(output, state, status):
    best = {"format_version": 1, "classes": list(CLASSES), "config": state["config"],
            "data_fingerprint": state["data_fingerprint"], "epoch": state["best_epoch"],
            "metrics": state["best_metrics"], "model": state["best_model"]}
    save_checkpoint(output / "best.pt", best)
    write_csv(output / "history.csv", state["history"])
    write_csv(output / "val_predictions.csv", state["best_predictions"])
    write_json(output / "summary.json", {"status": status, "completed_epochs": state["epoch"],
               "best_epoch": state["best_epoch"], "selection_metric": state["config"]["selection_metric"],
               "best_validation": state["best_metrics"], "classes": list(CLASSES),
               "data_fingerprint": state["data_fingerprint"], "config": state["config"]})


def train(config, train_data, val_data, audit, resume=False):
    output = Path(config["output"])
    device = torch.device(config["device"])
    with output_lock(output):
        checkpoint = None
        if resume:
            checkpoint = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
            if checkpoint.get("format_version") != 1 or checkpoint.get("classes") != list(CLASSES):
                raise ValueError("Unsupported checkpoint format or class order.")
            if checkpoint["data_fingerprint"] != audit["fingerprint"]:
                raise ValueError("The videos, frame lists, labels or splits differ from the saved run.")
            immutable = ("dataset", "num_frames", "image_size", "seed", "batch_size", "epochs",
                         "learning_rate", "weight_decay", "selection_metric", "amp")
            changed = [key for key in immutable if config[key] != checkpoint["config"][key]]
            if changed:
                raise ValueError(f"Resume requires the saved training settings: {changed}")
            config["weights"] = checkpoint["config"]["weights"]
            config["weights_path"] = checkpoint["config"]["weights_path"]
        elif any((output / name).exists() for name in ("last.pt", "best.pt", "history.csv")):
            raise FileExistsError(f"Training outputs exist in {output}. Use the same settings with --resume.")
        write_json(output / "config.json", config)
        write_json(output / "data.json", audit)
        seed_everything(config["seed"])
        model = build_resnet3d("none" if checkpoint else config["weights"],
                               None if checkpoint else config["weights_path"]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
        scaler = create_scaler(config["amp"] and device.type == "cuda")
        history, best_score, best_epoch, best_model, best_metrics, best_predictions = [], None, 0, None, None, None
        start_epoch = 1
        if checkpoint:
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            scaler.load_state_dict(checkpoint["scaler"])
            restore_random_state(checkpoint["rng"])
            history = checkpoint["history"]
            best_score, best_epoch = checkpoint["best_score"], checkpoint["best_epoch"]
            best_model, best_metrics = checkpoint["best_model"], checkpoint["best_metrics"]
            best_predictions = checkpoint["best_predictions"]
            start_epoch = checkpoint["epoch"] + 1
            checkpoint["config"] = config
            save_derived_outputs(output, checkpoint, "running")
        state = checkpoint
        try:
            for epoch in range(start_epoch, config["epochs"] + 1):
                started = time.monotonic()
                learning_rate = optimizer.param_groups[0]["lr"]
                train_metrics, _ = run_epoch(model, make_loader(train_data, config, True, epoch), device,
                                              optimizer, scaler, config["amp"])
                val_metrics, predictions = run_epoch(model, make_loader(val_data, config, False, epoch), device)
                score = selection_score(val_metrics, config["selection_metric"])
                if best_score is None or score > tuple(best_score):
                    best_score, best_epoch, best_metrics, best_predictions = score, epoch, val_metrics, predictions
                    best_model = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                scheduler.step()
                history.append({"epoch": epoch, "learning_rate": learning_rate,
                                "train_loss": train_metrics["loss"], "train_accuracy": train_metrics["accuracy"],
                                **{f"val_{key}": val_metrics[key] for key in
                                   ("loss", "accuracy", "auc", "macro_f1", "balanced_accuracy", "sensitivity", "specificity")},
                                "seconds": time.monotonic() - started})
                state = {"format_version": 1, "classes": list(CLASSES), "config": config,
                         "data_fingerprint": audit["fingerprint"], "epoch": epoch,
                         "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                         "history": history, "best_score": best_score, "best_epoch": best_epoch,
                         "best_model": best_model, "best_metrics": best_metrics, "best_predictions": best_predictions,
                         "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                                 "torch": torch.get_rng_state(),
                                 "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}}
                # last.pt is authoritative; derived files can be rebuilt after an interrupted write.
                save_checkpoint(output / "last.pt", state)
                save_derived_outputs(output, state, "running")
                auc_text = "n/a" if val_metrics["auc"] is None else f"{val_metrics['auc']:.4f}"
                print(f"Epoch {epoch}/{config['epochs']}  train_loss={train_metrics['loss']:.4f}  "
                      f"val_loss={val_metrics['loss']:.4f}  accuracy={val_metrics['accuracy']:.4f}  "
                      f"AUC={auc_text}  macro_F1={val_metrics['macro_f1']:.4f}", flush=True)
        except KeyboardInterrupt:
            if (output / "last.pt").is_file():
                committed = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
                save_derived_outputs(output, committed, "interrupted")
            raise
        if state is not None:
            save_derived_outputs(output, state, "completed")
        print(f"Training completed. Best epoch {best_epoch}. Outputs: {output}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(DATASET_FOLDERS))
    parser.add_argument("--data-root", type=Path, help="Extracted dataset or download directory")
    parser.add_argument("--frames-root", type=Path, help="Override the directory containing benign/ and malignant/")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=112)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--weights", choices=("kinetics400", "none"), default="kinetics400")
    parser.add_argument("--weights-path", type=Path, help="Local torchvision Kinetics-400 R3D-18 state dict")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda:N")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--selection-metric", choices=("auc", "macro_f1", "accuracy"), default="auc")
    parser.add_argument("--resume", action="store_true", help="Continue output/last.pt with the same training settings")
    parser.add_argument("--check-data", action="store_true", help="Validate extracted files and print split counts")
    args = parser.parse_args(argv)
    positive = (args.num_frames, args.image_size, args.batch_size, args.epochs)
    if min(positive) < 1 or args.num_workers < 0:
        parser.error("Frame count, image size, batch size and epochs must be positive; workers must be nonnegative.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive.")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("Weight decay must be finite and nonnegative.")
    config = vars(args).copy()
    config.pop("no_amp")
    config.pop("resume")
    config.pop("check_data")
    config["amp"] = not args.no_amp
    config["data_root"] = str((args.data_root or PROJECT_ROOT / "dataset" / DATASET_FOLDERS[args.dataset]).resolve())
    config["frames_root"] = str(args.frames_root.resolve()) if args.frames_root else None
    config["weights_path"] = str(args.weights_path.resolve()) if args.weights_path else None
    config["output"] = str((args.output or HERE / "runs" / args.dataset / f"r3d18_seed{args.seed}").resolve())
    config["device"] = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(config["device"])
    if device.type not in ("cpu", "cuda") or device.type == "cuda" and not torch.cuda.is_available():
        parser.error("Choose an available CPU or CUDA device.")
    return parser, args, config


def main(argv=None):
    parser, args, config = parse_args(argv)
    try:
        train_data, val_data, audit = load_datasets(config["dataset"], config["data_root"], config["num_frames"],
                                                   config["image_size"], config["seed"], config["frames_root"])
        print(json.dumps({key: audit[key] for key in ("dataset", "root", "classes", "class_counts", "corrections")},
                         ensure_ascii=False), flush=True)
        if not args.check_data:
            train(config, train_data, val_data, audit, args.resume)
    except KeyboardInterrupt:
        parser.exit(130, "Training interrupted. Resume with the same settings and --resume.\n")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Training stopped: {exc}\n")


if __name__ == "__main__":
    main()
