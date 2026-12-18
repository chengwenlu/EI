"""Evaluate an existing checkpoint without updating parameters."""

import argparse

from ahu.environment import require_dependencies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--data-root")
    parser.add_argument("--manifest")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int)
    args = parser.parse_args()
    if args.num_workers is not None and args.num_workers < 0:
        parser.error("num_workers must be nonnegative.")
    try:
        require_dependencies("evaluate")
    except RuntimeError as exc:
        parser.error(str(exc))
    from ahu.engine import run_evaluation

    run_evaluation(args.checkpoint, args.output, args.split, args.data_root, args.manifest, args.device, args.num_workers)


if __name__ == "__main__":
    main()
