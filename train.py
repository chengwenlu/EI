"""Train an AHU classifier with a configurable frame encoder and pooling."""

import argparse
import copy

from ahu.common import load_config, project_path, validate_model_config
from ahu.constants import BACKBONES, POOLING_MODES
from ahu.environment import require_dependencies
from ahu.runtime import stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--backbone", choices=BACKBONES)
    parser.add_argument("--pooling", choices=POOLING_MODES)
    parser.add_argument("--data-root")
    parser.add_argument("--manifest")
    parser.add_argument("--output")
    parser.add_argument("--device")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--num-frames", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--encoder-weights", help="Local full ImageNet classification state_dict for the selected encoder")
    parser.add_argument("--pretrained", dest="pretrained", action="store_true", default=None)
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false", default=None)
    parser.add_argument("--resume", help="Resume last.pt with its saved configuration and RNG state")
    parser.add_argument("--check-startup", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        require_dependencies("train")
    except RuntimeError as exc:
        parser.error(str(exc))
    # Heavy imports come after parse_args, so --help never loads a model.
    with stage("Importing training modules (PyTorch first)"):
        from ahu.engine import load_checkpoint, run_training
    if args.check_startup:
        return

    with stage("Reading training configuration"):
        config = copy.deepcopy(load_checkpoint(args.resume)["config"]) if args.resume else load_config(args.config)
    if args.resume:
        run_dir = project_path(args.resume).parent
        config["data"]["manifest"] = str(run_dir / "manifest.json")
        config["train"]["output"] = str(run_dir)
    overrides = {
        "data": {"root": args.data_root, "manifest": args.manifest, "num_workers": args.num_workers, "num_frames": args.num_frames},
        "model": {"backbone": args.backbone, "pooling": args.pooling, "encoder_weights": args.encoder_weights, "pretrained": args.pretrained},
        "train": {"output": args.output, "device": args.device, "epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed},
    }
    if args.resume:
        forbidden = {"model": overrides["model"], "data": {"num_frames": args.num_frames}, "train": {"epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed}}
        for section, values in forbidden.items():
            for key, value in values.items():
                if value is not None and value != config[section].get(key):
                    parser.error(f"Cannot change {section}.{key} when resuming an experiment.")
    for section, values in overrides.items():
        config[section].update({key: value for key, value in values.items() if value is not None})
    if (args.backbone is not None or args.pooling is not None or args.seed is not None) and not args.output and not args.resume:
        recipe = {"frozen": "_frozen", "layer4_after_warmup": "_finetune"}.get(config["train"].get("encoder_policy"), "")
        backbone = config["model"]["backbone"]
        prefix = "" if backbone == "resnet18" else f"{backbone}_"
        pooling = config["model"]["pooling"]
        if pooling == "maxsoft" and config["model"].get("maxsoft_density", "none") != "none":
            pooling += "_" + config["model"]["maxsoft_density"]
        config["train"]["output"] = f"runs/{prefix}{pooling}{recipe}_seed{config['train']['seed']}"
    if config["train"]["batch_size"] < 1 or config["train"]["epochs"] < 1 or config["data"]["num_workers"] < 0 or config["data"]["num_frames"] < 1:
        parser.error("Batch size, epochs and num_frames must be positive; num_workers must be nonnegative.")
    validate_model_config(config["model"])
    run_training(config, args.resume)


if __name__ == "__main__":
    main()
