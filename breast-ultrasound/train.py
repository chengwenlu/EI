"""Train breast ultrasound video backbones on official splits or WHBUS training folds."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import csv
import json
import math
import os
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
from backbone_specs import BACKBONES, OFFICIAL_FINGERPRINTS, backbone_spec
from evidence_pooling import POOLING
from models import build_backbone, build_resnet3d, cached_weights_path, classifier_module
from prepare_backbones import file_sha256
from training_config import (IMMUTABLE_SETTINGS, WHBUS_CV_PROTOCOLS, WHBUS_FINAL_PROTOCOL, WHBUS_INPUT_PROTOCOL,
                             default_output, training_defaults, whbus_input_output, whbus_lr_output)
from whbus_folds import FOLDS, make_fold_datasets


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


def run_epoch(model, loader, device, optimizer=None, scaler=None, amp=True,
              label_smoothing=0.0, gradient_clip_norm=0.0):
    training = optimizer is not None
    model.train(training)
    loss_function = nn.CrossEntropyLoss(label_smoothing=label_smoothing if training else 0.0)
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
                if gradient_clip_norm:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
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


def selection_score(metrics, metric, accuracy_auc_tiebreak=True):
    primary = metrics[metric] if metrics[metric] is not None else -1.0
    if metric == "accuracy" and accuracy_auc_tiebreak:
        auc = metrics["auc"] if metrics["auc"] is not None else -1.0
        return primary, metrics["macro_f1"], auc, -metrics["loss"]
    return primary, metrics["macro_f1"], -metrics["loss"]


def create_optimizer(model, config):
    if config["backbone_lr_multiplier"] == 1 and not config["exclude_norm_bias_decay"]:
        return torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    classifier = {id(parameter) for parameter in classifier_module(model).parameters()}
    if config.get("pooling", "mean") != "mean":
        classifier.update(id(p) for p in model.avgpool.parameters())
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        head = id(parameter) in classifier
        decay = not config["exclude_norm_bias_decay"] or parameter.ndim > 1 and not name.endswith(".bias")
        key = head, decay
        if key not in groups:
            groups[key] = {"params": [], "name": ("head" if head else "backbone") + ("_decay" if decay else "_no_decay"),
                           "lr": config["learning_rate"] * (1.0 if head else config["backbone_lr_multiplier"]),
                           "weight_decay": config["weight_decay"] if decay else 0.0}
        groups[key]["params"].append(parameter)
    return torch.optim.AdamW(list(groups.values()), lr=config["learning_rate"])


def learning_rate_factor(epoch_index, config):
    """LambdaLR uses a zero-based index; the final trained epoch reaches min_lr_factor."""
    epoch = epoch_index + 1
    warmup = config["warmup_epochs"]
    if epoch <= warmup:
        fraction = (epoch - 1) / (warmup - 1) if warmup > 1 else 1.0
        return config["warmup_start_factor"] + (1 - config["warmup_start_factor"]) * fraction
    progress = min(1.0, max(0.0, (epoch - warmup) / max(1, config["epochs"] - warmup)))
    return config["min_lr_factor"] + (1 - config["min_lr_factor"]) * (1 + math.cos(math.pi * progress)) / 2


def create_scheduler(optimizer, config):
    if config["protocol"] == "legacy" and config["warmup_epochs"] == 0 and config["min_lr_factor"] == 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: learning_rate_factor(epoch, config))


def update_stopping(previous, metrics, epoch, config):
    """Patience follows primary metric improvements, independently of checkpoint tie breaks."""
    result = dict(previous or {"best_value": None, "bad_epochs": 0})
    value = metrics[config["selection_metric"]]
    if value is None:
        value = metrics["macro_f1"]
    if result["best_value"] is None or value > result["best_value"] + config["early_stopping_min_delta"]:
        result.update(best_value=value, bad_epochs=0)
    else:
        result["bad_epochs"] += 1
    result["stopped_early"] = bool(config["early_stopping_patience"] and epoch >= config["min_epochs"]
                                   and result["bad_epochs"] >= config["early_stopping_patience"]
                                   and epoch < config["epochs"])
    return result


def restore_random_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_derived_outputs(output, state, status):
    best = {"format_version": 2, "classes": list(CLASSES), "config": state["config"],
            "data_fingerprint": state["data_fingerprint"], "epoch": state["best_epoch"],
            "metrics": state["best_metrics"], "model": state["best_model"]}
    save_checkpoint(output / "best.pt", best)
    write_csv(output / "history.csv", state["history"])
    write_csv(output / "val_predictions.csv", state["best_predictions"])
    stopped_early = state.get("early_stopping", {}).get("stopped_early", False)
    write_json(output / "summary.json", {"status": status, "completed_epochs": state["epoch"],
               "planned_epochs": state["config"]["epochs"], "stopped_early": stopped_early,
               "stop_reason": "early_stopping" if stopped_early else "max_epochs" if status == "completed" else None,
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
            if checkpoint.get("format_version") not in (1, 2) or checkpoint.get("classes") != list(CLASSES):
                raise ValueError("Unsupported checkpoint format or class order.")
            if checkpoint["data_fingerprint"] != audit["fingerprint"]:
                raise ValueError("The videos, frame lists, labels or splits differ from the saved run.")
            saved_config = training_defaults(checkpoint["config"]["dataset"], checkpoint["config"].get("protocol", "legacy"))
            saved_config.update(checkpoint["config"])
            changed = [key for key in ("dataset",) + IMMUTABLE_SETTINGS if config[key] != saved_config[key]]
            if changed:
                raise ValueError(f"Resume requires the saved training settings: {changed}")
            config["weights"] = checkpoint["config"]["weights"]
            config["weights_path"] = checkpoint["config"]["weights_path"]
        elif any((output / name).exists() for name in ("last.pt", "best.pt", "history.csv")):
            raise FileExistsError(f"Training outputs exist in {output}. Use the same settings with --resume.")
        write_json(output / "config.json", config)
        write_json(output / "data.json", audit)
        os.environ.setdefault("TORCH_HOME", str(HERE / "artifacts" / "torch"))
        seed_everything(config["seed"])
        initialization = ("none" if checkpoint else config["weights"], None if checkpoint else config["weights_path"])
        if config["backbone"] == "r3d18":
            model = build_resnet3d(*initialization, dropout=config["dropout"])
        else:
            model = build_backbone(config["backbone"], *initialization, dropout=config["dropout"],
                                   num_frames=config["num_frames"], pooling=config["pooling"], seed=config["seed"])
        model = model.to(device)
        if not checkpoint:
            metadata = backbone_spec(config["backbone"])
            weight_file = Path(config["weights_path"]) if config["weights_path"] else cached_weights_path(config["backbone"])
            metadata.update(backbone=config["backbone"], weights=config["weights"], pooling=config["pooling"],
                            parameters=sum(parameter.numel() for parameter in model.parameters()),
                            trainable_parameters=sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
                            input_shape=[3, config["num_frames"], config["image_size"], config["image_size"]],
                            torch_version=str(torch.__version__),
                            stochastic_depth_max=0.1 if config["backbone"] in ("swin3d_t", "mvit_v2_s") else 0.0)
            if (config["weights"] != "none" or config["weights_path"]) and weight_file.is_file():
                metadata.update(weights_file=str(weight_file), weights_sha256=file_sha256(weight_file))
            write_json(output / "model.json", metadata)
        optimizer = create_optimizer(model, config)
        scheduler = create_scheduler(optimizer, config)
        scaler = create_scaler(config["amp"] and device.type == "cuda")
        history, best_score, best_epoch, best_model, best_metrics, best_predictions = [], None, 0, None, None, None
        start_epoch = 1
        accuracy_auc_tiebreak = True
        if checkpoint:
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            scaler.load_state_dict(checkpoint["scaler"])
            restore_random_state(checkpoint["rng"])
            history = checkpoint["history"]
            best_score, best_epoch = checkpoint["best_score"], checkpoint["best_epoch"]
            # Keep the comparison rule of an older run that explicitly selected by accuracy.
            if config["selection_metric"] == "accuracy" and len(best_score) == 3:
                accuracy_auc_tiebreak = False
            best_model, best_metrics = checkpoint["best_model"], checkpoint["best_metrics"]
            best_predictions = checkpoint["best_predictions"]
            start_epoch = checkpoint["epoch"] + 1
            checkpoint["config"] = config
            save_derived_outputs(output, checkpoint, "running")
        state = checkpoint
        stopping = checkpoint.get("early_stopping") if checkpoint else None
        if stopping and stopping.get("stopped_early"):
            save_derived_outputs(output, checkpoint, "completed")
            print(f"Training already completed by early stopping at epoch {checkpoint['epoch']}.", flush=True)
            return
        try:
            for epoch in range(start_epoch, config["epochs"] + 1):
                started = time.monotonic()
                learning_rate = optimizer.param_groups[0]["lr"]
                train_metrics, _ = run_epoch(model, make_loader(train_data, config, True, epoch), device,
                                              optimizer, scaler, config["amp"],
                                              label_smoothing=config["label_smoothing"],
                                              gradient_clip_norm=config["gradient_clip_norm"])
                val_metrics, predictions = run_epoch(model, make_loader(val_data, config, False, epoch), device)
                score = selection_score(val_metrics, config["selection_metric"], accuracy_auc_tiebreak)
                if best_score is None or score > tuple(best_score):
                    best_score, best_epoch, best_metrics, best_predictions = score, epoch, val_metrics, predictions
                    best_model = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                stopping = update_stopping(stopping, val_metrics, epoch, config)
                head_rate = next((group["lr"] for group in optimizer.param_groups if group.get("name", "").startswith("head")), learning_rate)
                scheduler.step()
                history.append({"epoch": epoch, "learning_rate": learning_rate,
                                "head_learning_rate": head_rate,
                                "train_loss": train_metrics["loss"], "train_accuracy": train_metrics["accuracy"],
                                **{f"val_{key}": val_metrics[key] for key in
                                   ("loss", "accuracy", "auc", "macro_f1", "balanced_accuracy", "sensitivity", "specificity")},
                                "seconds": time.monotonic() - started})
                state = {"format_version": 2, "classes": list(CLASSES), "config": config,
                         "data_fingerprint": audit["fingerprint"], "epoch": epoch,
                         "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                         "history": history, "best_score": best_score, "best_epoch": best_epoch,
                         "best_model": best_model, "best_metrics": best_metrics, "best_predictions": best_predictions,
                         "early_stopping": stopping,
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
                if stopping["stopped_early"]:
                    print(f"Early stopping after {stopping['bad_epochs']} epochs without sufficient primary-metric improvement.", flush=True)
                    break
        except KeyboardInterrupt:
            if (output / "last.pt").is_file():
                committed = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
                save_derived_outputs(output, committed, "interrupted")
            raise
        if state is not None:
            save_derived_outputs(output, state, "completed")
        print(f"Training completed. Best epoch {best_epoch}. Outputs: {output}", flush=True)


def whbus_fold_output(config):
    directory = HERE / "runs/whbus" / config["protocol"]
    if config["protocol"] == WHBUS_INPUT_PROTOCOL:
        return whbus_input_output(directory, config["num_frames"], config["image_size"], config["fold"], config["seed"])
    return whbus_lr_output(directory, config["learning_rate"], config["fold"], config["seed"])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(DATASET_FOLDERS))
    parser.add_argument("--backbone", choices=BACKBONES)
    parser.add_argument("--pooling", choices=POOLING, help="Optional MC3-18 readout for the pooling ablation")
    parser.add_argument("--protocol", choices=("legacy", "whbus_v1", "backbone_v1", WHBUS_FINAL_PROTOCOL,
                                               *WHBUS_CV_PROTOCOLS))
    parser.add_argument("--fold-manifest", type=Path, help="Pinned WHBUS training-fold manifest for a three-fold study")
    parser.add_argument("--fold", type=int, choices=FOLDS)
    parser.add_argument("--data-root", type=Path, help="Extracted dataset or download directory")
    parser.add_argument("--frames-root", type=Path, help="Override the directory containing benign/ and malignant/")
    parser.add_argument("--output", type=Path)
    integer_settings = ("num_frames", "image_size", "batch_size", "epochs", "num_workers", "seed",
                        "warmup_epochs", "early_stopping_patience", "min_epochs")
    float_settings = ("learning_rate", "weight_decay", "backbone_lr_multiplier", "dropout", "label_smoothing",
                      "gradient_clip_norm", "warmup_start_factor", "min_lr_factor", "early_stopping_min_delta")
    for name in integer_settings:
        parser.add_argument("--" + name.replace("_", "-"), type=int)
    for name in float_settings:
        parser.add_argument("--" + name.replace("_", "-"), type=float)
    parser.add_argument("--weights", choices=("kinetics400", "none"))
    parser.add_argument("--weights-path", type=Path, help="Local official Kinetics-400 checkpoint for the selected backbone")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda:N")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--selection-metric", choices=("auc", "macro_f1", "accuracy"))
    decay = parser.add_mutually_exclusive_group()
    decay.add_argument("--exclude-norm-bias-decay", dest="exclude_norm_bias_decay", action="store_true", default=None)
    decay.add_argument("--decay-norm-bias", dest="exclude_norm_bias_decay", action="store_false")
    parser.add_argument("--resume", action="store_true", help="Continue output/last.pt with the same training settings")
    parser.add_argument("--check-data", action="store_true", help="Validate extracted files and print split counts")
    parser.add_argument("--print-config", action="store_true", help="Print resolved settings without opening data or building a model")
    args = parser.parse_args(argv)
    if args.dataset != "whbus" and args.protocol in ("whbus_v1", WHBUS_FINAL_PROTOCOL, *WHBUS_CV_PROTOCOLS):
        parser.error(f"{args.protocol} is exclusively for WHBUS.")
    saved = {}
    output = args.output
    protocol_hint = args.protocol
    if (protocol_hint is None and args.backbone not in (None, "r3d18")
            and args.backbone != training_defaults(args.dataset)["backbone"]):
        protocol_hint = "backbone_v1"
    if args.resume:
        if output is None and protocol_hint in WHBUS_CV_PROTOCOLS and args.fold is not None:
            prior = training_defaults(args.dataset, protocol_hint)
            for key in ("num_frames", "image_size", "learning_rate", "seed"):
                value = getattr(args, key)
                if value is not None:
                    prior[key] = value
            output = whbus_fold_output(dict(prior, fold=args.fold))
        output = output or default_output(args.dataset, args.seed if args.seed is not None else 42,
                                           protocol_hint, args.backbone, args.pooling or "mean")
        saved_path = output / "config.json"
        if not saved_path.is_file() and args.output is None and args.protocol is None and not args.backbone and not args.pooling:
            for old_protocol in (("whbus_v1", "legacy") if args.dataset == "whbus" else ("legacy",)):
                historical = default_output(args.dataset, args.seed if args.seed is not None else 42, old_protocol)
                if (historical / "config.json").is_file():
                    output, saved_path = historical, historical / "config.json"
                    break
        try:
            saved = json.loads(saved_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            parser.error(f"Cannot read resume configuration: {exc}")
        if saved.get("dataset") != args.dataset:
            parser.error("The resumed dataset must match config.json.")
    protocol = args.protocol or (saved.get("protocol", "legacy") if saved else protocol_hint)
    try:
        config = training_defaults(args.dataset, protocol)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    config.update(saved)
    config["backbone"] = args.backbone or config["backbone"]
    config["pooling"] = args.pooling or config["pooling"]
    if config["pooling"] not in POOLING or (config["pooling"] != "mean" and
                                           (config["backbone"] != "mc3_18" or protocol != "backbone_v1")):
        parser.error("Non-default pooling requires --backbone mc3_18 --protocol backbone_v1.")
    config["normalization"] = backbone_spec(config["backbone"])["normalization"]
    if args.protocol is not None:
        config["protocol"] = args.protocol
    for name in integer_settings + float_settings + ("weights", "selection_metric", "exclude_norm_bias_decay"):
        value = getattr(args, name)
        if value is not None:
            config[name] = value
    positive = tuple(config[key] for key in ("num_frames", "image_size", "batch_size", "epochs"))
    if min(positive) < 1 or config["num_workers"] < 0:
        parser.error("Frame count, image size, batch size and epochs must be positive; workers must be nonnegative.")
    if any(not math.isfinite(config[key]) for key in float_settings):
        parser.error("All numerical training settings must be finite.")
    if config["learning_rate"] <= 0 or config["backbone_lr_multiplier"] <= 0:
        parser.error("Learning rates must be positive.")
    if any(config[key] < 0 for key in ("weight_decay", "gradient_clip_norm", "early_stopping_min_delta")):
        parser.error("Weight decay, gradient clipping and early stopping delta must be nonnegative.")
    if not 0 <= config["dropout"] < 1 or not 0 <= config["label_smoothing"] < 1:
        parser.error("Dropout and label smoothing must be in [0, 1).")
    if not 0 < config["warmup_start_factor"] <= 1 or not 0 <= config["min_lr_factor"] <= 1:
        parser.error("Warm-up start factor must be in (0, 1]; minimum LR factor must be in [0, 1].")
    if (not 0 <= config["warmup_epochs"] < config["epochs"] or not 0 <= config["min_epochs"] <= config["epochs"]
            or config["early_stopping_patience"] < 0):
        parser.error("Warm-up must be shorter than training; min epochs must fit the budget; patience must be nonnegative.")
    if config["backbone"] == "mvit_v2_s" and (config["num_frames"] != 16 or config["image_size"] != 224):
        parser.error("The official torchvision MViTv2-S implementation requires 16 frames at 224x224.")
    config["dataset"] = args.dataset
    config["amp"] = False if args.no_amp else saved.get("amp", True)
    config["data_root"] = str(Path(args.data_root or saved.get("data_root") or PROJECT_ROOT / "dataset" / DATASET_FOLDERS[args.dataset]).resolve())
    for key in ("frames_root", "weights_path"):
        value = getattr(args, key) or saved.get(key)
        config[key] = str(Path(value).resolve()) if value else None
    fold = args.fold if args.fold is not None else saved.get("fold")
    fold_manifest = args.fold_manifest or saved.get("fold_manifest")
    if config["protocol"] in WHBUS_CV_PROTOCOLS:
        if fold not in FOLDS or not fold_manifest:
            parser.error(f"{config['protocol']} requires --fold and --fold-manifest.")
        if config["backbone"] != "tsm_resnet50" or config["selection_metric"] != "accuracy":
            parser.error(f"{config['protocol']} uses TSM-ResNet50 and selects by validation accuracy.")
        config.update(fold=fold, fold_manifest=str(Path(fold_manifest).resolve()))
        output = output or whbus_fold_output(config)
    elif fold is not None or fold_manifest:
        parser.error("--fold and --fold-manifest require a WHBUS cross-validation protocol.")
    config["output"] = str((output or default_output(args.dataset, config["seed"], config["protocol"],
                                                     config["backbone"], config["pooling"])).resolve())
    config["device"] = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(config["device"])
    if device.type not in ("cpu", "cuda") or device.type == "cuda" and not torch.cuda.is_available():
        parser.error("Choose an available CPU or CUDA device.")
    reference = training_defaults(args.dataset, config["protocol"])
    reference.update(backbone=config["backbone"], normalization=config["normalization"], pooling=config["pooling"])
    config["protocol_overrides"] = [key for key in reference if key not in ("num_workers", "seed", "comparison_seeds")
                                    and config[key] != reference[key]]
    return parser, args, config


def load_training_data(config):
    training, validation, audit = load_datasets(config["dataset"], config["data_root"], config["num_frames"],
                                               config["image_size"], config["seed"], config["frames_root"],
                                               config["augmentation"], config["normalization"])
    if config["protocol"] in WHBUS_CV_PROTOCOLS:
        return make_fold_datasets(training, audit, config)
    if (config["protocol"] in ("backbone_v1", WHBUS_FINAL_PROTOCOL)
            and audit["fingerprint"] != OFFICIAL_FINGERPRINTS[config["dataset"]]):
        raise ValueError("This protocol requires the audited publisher split, corrected labels and complete frame lists.")
    return training, validation, audit


def main(argv=None):
    parser, args, config = parse_args(argv)
    if args.print_config:
        print(json.dumps(config, indent=2, ensure_ascii=False), flush=True)
        return
    try:
        train_data, val_data, audit = load_training_data(config)
        print(json.dumps({"protocol": config["protocol"], "protocol_overrides": config["protocol_overrides"],
                          "selection_metric": config["selection_metric"], "fold": config.get("fold")}), flush=True)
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
