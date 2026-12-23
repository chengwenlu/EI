"""Create a portable manifest and fixed 80/20 split without training."""

import argparse

from ahu.common import load_config, project_path, write_json
from ahu.environment import require_dependencies
from ahu.metadata import load_manifest, make_grouped_manifest, make_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--data-root")
    parser.add_argument("--output", help="Manifest JSON path")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grouped-from", help="Build a new split from an existing manifest and its complete duplicate report")
    parser.add_argument("--duplicate-report", help="Full data report directory for --grouped-from")
    parser.add_argument("--verify-images", dest="verify_images", action="store_true", default=True)
    parser.add_argument("--no-verify-images", dest="verify_images", action="store_false")
    args = parser.parse_args()
    if bool(args.grouped_from) != bool(args.duplicate_report):
        parser.error("--grouped-from and --duplicate-report must be provided together.")
    try:
        require_dependencies("prepare")
    except RuntimeError as exc:
        parser.error(str(exc))
    if args.grouped_from:
        output = project_path(args.output or f"artifacts/ahu_grouped_seed{args.seed}.json")
    else:
        config = load_config(args.config)
        root = project_path(args.data_root or config["data"]["root"])
        output = project_path(args.output or config["data"]["manifest"])
    if output.exists():
        raise FileExistsError(f"Manifest already exists: {output}. Use a new --output to preserve existing experiments.")
    if args.grouped_from:
        source = load_manifest(project_path(args.grouped_from))
        manifest = make_grouped_manifest(source, project_path(args.duplicate_report), args.seed)
    else:
        manifest = make_manifest(root, args.seed, args.verify_images)
    write_json(output, manifest, atomic=True)
    audit = manifest["audit"]
    print(f"Manifest saved to {output}")
    print(f"Usable samples: {audit['usable_samples']}, frames: {audit['usable_frames']}")
    print(f"Train: {len(manifest['splits']['train'])}, validation: {len(manifest['splits']['val'])}")
    corrupt_count = len(audit['corrupt_frames_excluded']) if audit["image_contents_verified"] else "not checked (--no-verify-images)"
    print(f"Excluded empty samples: {len(audit['excluded_samples'])}, corrupt frames: {corrupt_count}")
    if args.grouped_from:
        protocol = manifest["split_protocol"]
        print(f"Sample groups: {protocol['num_groups']}, cross-split duplicate hashes: {protocol['cross_split_duplicate_hashes']}")
    for split, support in manifest["class_support"].items():
        missing = [name for name, count in support.items() if not count]
        if missing:
            print(f"Classes absent from {split}: {', '.join(missing)}")


if __name__ == "__main__":
    main()
