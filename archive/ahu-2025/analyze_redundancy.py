"""Measure AHU frame similarity or checkpoint sensitivity without training."""

import argparse

from ahu.common import load_config, new_output_dir, project_path
from ahu.environment import require_dependencies
from ahu.runtime import stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    data = commands.add_parser("data", help="Training-free decoded duplicate and SSIM analysis")
    data.add_argument("--config", default="configs/baseline.yaml")
    data.add_argument("--data-root")
    data.add_argument("--manifest")
    data.add_argument("--output", default="reports/redundancy")
    data.add_argument("--split", choices=("all", "train", "val"), default="all")
    data.add_argument("--num-frames", type=int, help="Defaults to the same frame count as the training config")
    data.add_argument("--max-frames", type=int, default=64)
    data.add_argument("--thresholds", type=float, nargs="+", default=[0.90, 0.95, 0.98])
    data.add_argument("--limit-samples", type=int, help="Optional quick subset in deterministic manifest order")
    plot = commands.add_parser("plot", help="Regenerate a distribution plot from saved summary.json and per_sample.csv")
    plot.add_argument("--input", required=True, help="Directory containing the saved analysis statistics")
    plot.add_argument("--output", help="Plot output directory, defaults to --input")
    predictions = commands.add_parser("predictions", help="Evaluate controlled frame repetition on saved checkpoints")
    predictions.add_argument("--checkpoint", action="append", required=True, help="Repeat this option to compare both baselines")
    predictions.add_argument("--output", default="reports/repetition")
    predictions.add_argument("--data-root")
    predictions.add_argument("--manifest")
    predictions.add_argument("--split", choices=("train", "val"), default="val")
    predictions.add_argument("--device", default="auto")
    predictions.add_argument("--num-workers", type=int)
    predictions.add_argument("--batch-size", type=int)
    predictions.add_argument("--copies", type=int, nargs="+", default=[0, 1, 2, 4, 8])
    natural = commands.add_parser("natural", help="Compare fixed eight-frame high- and low-similarity inputs")
    natural.add_argument("--checkpoint", action="append", required=True)
    natural.add_argument("--output", default="reports/natural_similarity")
    natural.add_argument("--pairs", help="Shared frame selections JSON, created if absent")
    natural.add_argument("--data-root")
    natural.add_argument("--manifest")
    natural.add_argument("--device", default="auto")
    natural.add_argument("--num-workers", type=int)
    natural.add_argument("--batch-size", type=int)
    for command in (data, plot, predictions, natural):
        command.add_argument("--check-startup", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        require_dependencies(args.mode)
    except RuntimeError as exc:
        parser.error(str(exc))
    if args.mode in ("data", "plot"):
        with stage("Importing analysis modules (installed PyTorch first)"):
            from ahu.metadata import load_manifest
            from ahu.redundancy import analyze_data, restore_distribution_plot
    elif args.mode == "predictions":
        with stage("Importing prediction modules (PyTorch first)"):
            from ahu.robustness import analyze_predictions
    else:
        with stage("Importing natural frame evaluation modules (PyTorch first)"):
            from ahu.natural import analyze_natural_pairs
    if args.check_startup:
        return
    if args.mode == "plot":
        try:
            path = restore_distribution_plot(project_path(args.input), project_path(args.output) if args.output else None)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(f"Distribution plot saved to {path}", flush=True)
    elif args.mode == "data":
        with stage("Reading analysis configuration and manifest"):
            config = load_config(args.config)
            manifest = load_manifest(project_path(args.manifest or config["data"]["manifest"]))
        root = project_path(args.data_root or config["data"]["root"])
        count = args.num_frames if args.num_frames is not None else config["data"]["num_frames"]
        if count < 1 or args.max_frames < 2 or (args.limit_samples is not None and args.limit_samples < 1):
            parser.error("num_frames >= 1, max_frames >= 2, and positive limit_samples are required.")
        analyze_data(manifest, root, new_output_dir(args.output), args.split, count, args.max_frames, tuple(args.thresholds), args.limit_samples)
    else:
        if (args.num_workers is not None and args.num_workers < 0) or (args.batch_size is not None and args.batch_size < 1):
            parser.error("num_workers must be nonnegative and batch_size must be positive.")
        if args.mode == "predictions":
            if any(k < 0 for k in args.copies):
                parser.error("copies must be nonnegative.")
            analyze_predictions(args.checkpoint, new_output_dir(args.output), args.data_root, args.manifest, args.split, args.device, args.num_workers, tuple(args.copies), args.batch_size)
        else:
            output = new_output_dir(args.output)
            pairs_path = project_path(args.pairs) if args.pairs else output / "frame_pairs.json"
            analyze_natural_pairs(args.checkpoint, output, pairs_path, args.data_root, args.manifest, args.device, args.num_workers, args.batch_size)


if __name__ == "__main__":
    main()
