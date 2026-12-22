"""Run the five AHU V3 variants across two encoders and three seeds serially."""

from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import csv
from functools import partial
import importlib.util
from itertools import combinations
from pathlib import Path
import signal
from statistics import mean, stdev
import sys

from ahu.common import digest, project_path, write_json
from ahu.metadata import load_manifest
from run_ahu_experiments import (
    _attempt, _finished_report, _finished_training, _handle_termination, _invoke,
    _next_attempt, _read_json, _record_state, _run_step, _suite_lock, recipe_for,
)


BACKBONES = ("resnet18", "mambaout_tiny")
SEEDS = (42, 43, 44)
VARIANTS = {
    "attention": {"pooling": "attention"},
    "v1": {"pooling": "redundancy_attention"},
    "maxsoft": {"pooling": "maxsoft", "maxsoft_density": "none"},
    "maxsoft_visual": {"pooling": "maxsoft", "maxsoft_density": "visual"},
    "v3": {"pooling": "maxsoft", "maxsoft_density": "visual_class"},
}
METRICS = ("top1", "top3", "macro_f1", "prediction_flip_rate", "correct_to_wrong_rate")


def training_jobs(stage: str):
    seeds = SEEDS[:1] if stage == "pilot" else SEEDS
    return [(backbone, seed, variant) for seed in seeds for backbone in BACKBONES for variant in VARIANTS]


def make_recipe(data_root, manifest_path):
    recipe = recipe_for(data_root, manifest_path)
    recipe["model"].update(maxsoft_beta=1.0, maxsoft_strength=1.0, maxsoft_threshold=0.90)
    return recipe


def validate_pairs(path: Path, manifest: dict):
    pairs = _read_json(path)
    if (pairs.get("manifest_fingerprint") != manifest["fingerprint"] or pairs.get("split") != "val"
            or pairs.get("num_frames") != 8 or pairs.get("seed") != 42
            or pairs.get("threshold") != 0.90 or pairs.get("candidate_draws_per_sample") != 32
            or pairs.get("fingerprint") != digest({key: value for key, value in pairs.items() if key != "fingerprint"})):
        raise ValueError("Use the saved natural frame selections for this grouped manifest and eight-frame protocol.")
    records = {row["sample_id"]: row for row in manifest["samples"]}
    ids = [row["sample_id"] for row in pairs["pairs"]]
    if not ids:
        raise ValueError("The saved natural frame comparison must include paired validation samples.")
    if len(ids) != len(set(ids)) or not set(ids) <= set(manifest["splits"]["val"]):
        raise ValueError("Natural frame pairs contain duplicated IDs or samples outside validation.")
    for row in pairs["pairs"]:
        if not row["low"]["max_pair_ssim"] < 0.90 <= row["high"]["max_pair_ssim"]:
            raise ValueError("Natural frame selections must separate the SSIM threshold.")
        length = len(records[row["sample_id"]]["frames"])
        for condition in ("low", "high"):
            indices = row[condition]["indices"]
            if (len(indices) != 8 or any(type(index) is not int for index in indices)
                    or indices != sorted(set(indices)) or indices[0] < 0 or indices[-1] >= length):
                raise ValueError("Saved natural frame indices do not match the source sample.")
    return pairs


def train_job(output, plan, state, backbone, seed, variant, device, invoke):
    name = f"{backbone}/seed{seed}/{variant}"
    base = output / "models" / name
    base.mkdir(parents=True, exist_ok=True)
    record = state["training"].setdefault(name, {"attempt": 1})
    directory = _attempt(base, record)
    if _finished_training(directory):
        _record_state(output, state, record, "completed")
        print(f"Skipping completed training {name}.", flush=True)
        return directory / "best.pt"
    if record.get("status") == "completed":
        raise RuntimeError(f"Completed model files are missing for {name}.")
    if (directory / "last.pt").is_file():
        command = ["train.py", "--resume", str(directory / "last.pt"), "--device", device,
                   "--manifest", str(output / "manifest.json")]
    else:
        directory = _next_attempt(base, record)
        config = copy.deepcopy(plan["recipe"])
        config["model"].update(backbone=backbone, encoder_weights=plan["encoder_weights"].get(backbone), **VARIANTS[variant])
        config["train"].update(seed=seed, output=str(directory), device=device)
        config_file = directory.with_suffix(".json")
        write_json(config_file, config, atomic=True)
        command = ["train.py", "--config", str(config_file)]
    print(f"Training {name} on {device}.", flush=True)
    _run_step(output, state, record, directory, command, _finished_training, invoke)
    return directory / "best.pt"


def evaluate_job(output, plan, state, backbone, seed, checkpoints, device, protocol, invoke):
    name = f"{backbone}/seed{seed}/{protocol}"
    base = output / "evaluations" / name
    base.mkdir(parents=True, exist_ok=True)
    record = state["evaluations"].setdefault(name, {"attempt": 1, "protocol": protocol})
    directory = _attempt(base, record)
    if _finished_report(directory, protocol):
        _record_state(output, state, record, "completed")
        return
    if record.get("status") == "completed":
        raise RuntimeError(f"Completed evaluation files are missing for {name}.")
    directory = _next_attempt(base, record)
    command = ["analyze_redundancy.py", protocol, "--manifest", str(output / "manifest.json"),
               "--data-root", plan["recipe"]["data"]["root"], "--device", device, "--output", str(directory)]
    for checkpoint in checkpoints:
        command.extend(["--checkpoint", str(checkpoint)])
    if protocol == "natural":
        command.extend(["--pairs", str(output / "natural_frame_pairs.json")])
    _run_step(output, state, record, directory, command, lambda path: _finished_report(path, protocol), invoke)


def _write_csv(path, rows, fields):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize(output, state, fingerprint):
    rows, paired, reports = [], [], {}
    for name, record in state["evaluations"].items():
        if record.get("status") != "completed":
            continue
        backbone, seed_text, protocol = name.split("/")
        path = _attempt(output / "evaluations" / name, record) / "summary.json"
        report = _read_json(path)
        if report["manifest_fingerprint"] != fingerprint or len(report["models"]) != len(VARIANTS):
            raise ValueError(f"Incomplete or mismatched V3 comparison: {path}")
        reports[name] = str(path.relative_to(output))
        for variant, model in zip(VARIANTS, report["models"]):
            expected = VARIANTS[variant]
            if model["pooling"] != expected["pooling"] or (expected["pooling"] == "maxsoft" and model["maxsoft_density"] != expected["maxsoft_density"]):
                raise ValueError(f"The evaluation variant order changed in {path}.")
            conditions = model["conditions"]
            if protocol == "predictions":
                conditions = {str(row["extra_copies"]): row for row in conditions}
            for condition, values in conditions.items():
                row = {"backbone": backbone, "seed": int(seed_text[4:]), "variant": variant,
                       "protocol": protocol, "condition": condition, "num_samples": model.get("num_samples", report.get("num_samples")),
                       **{metric: values.get(metric) for metric in METRICS}}
                if protocol == "natural" and condition == "high":
                    row.update({metric: model[metric] for metric in ("prediction_flip_rate", "correct_to_wrong_rate")})
                rows.append(row)
        for contrast in report.get("paired_correct_to_wrong", []):
            paired.append({"comparison": name, **contrast})

    identity = ["backbone", "seed", "variant", "protocol", "condition", "num_samples"]
    _write_csv(output / "results.csv", rows, [*identity, *METRICS])
    groups = defaultdict(list)
    comparisons = defaultdict(list)
    by_input = defaultdict(dict)
    for row in rows:
        groups[row["backbone"], row["variant"], row["protocol"], row["condition"]].append(row)
        by_input[row["backbone"], row["seed"], row["protocol"], row["condition"]][row["variant"]] = row
    for (backbone, seed, protocol, condition), variants in by_input.items():
        for reference, candidate in combinations(VARIANTS, 2):
            comparisons[backbone, reference, candidate, protocol, condition].append({
                metric: (variants[candidate][metric] - variants[reference][metric]) * 100
                if variants[reference][metric] is not None and variants[candidate][metric] is not None else None
                for metric in METRICS})
    aggregate = []
    for key, records in groups.items():
        aggregate.append({**dict(zip(("backbone", "variant", "protocol", "condition"), key)),
                          "seeds": sorted(row["seed"] for row in records), **_metric_statistics(records)})
    differences = []
    for key, records in comparisons.items():
        differences.append({**dict(zip(("backbone", "reference", "candidate", "protocol", "condition"), key)),
                            "num_seeds": len(records), "unit": "percentage_points", **_metric_statistics(records)})
    write_json(output / "summary.json", {"manifest_fingerprint": fingerprint, "reports": reports,
               "aggregate": aggregate, "paired_differences": differences, "shared_correct_comparisons": paired}, atomic=True)


def _metric_statistics(rows):
    result = {}
    for metric in METRICS:
        values = [row[metric] for row in rows if row[metric] is not None]
        result[metric] = {"n": len(values), "mean": mean(values) if values else None,
                          "std": stdev(values) if len(values) > 1 else None}
    return result


def run_suite(args, output, recipe):
    manifest = load_manifest(project_path(args.manifest))
    protocol = manifest["split_protocol"]
    if protocol.get("grouping") != "decoded_exact_frame_connected_components" or protocol.get("cross_split_duplicate_hashes") != 0:
        raise ValueError("Use the existing grouped AHU manifest with zero cross-split duplicate hashes.")
    pairs = validate_pairs(project_path(args.natural_pairs), manifest)
    if not Path(recipe["data"]["root"]).is_dir():
        raise FileNotFoundError(f"AHU data directory not found: {recipe['data']['root']}")
    if importlib.util.find_spec("timm") is None:
        raise RuntimeError("Install timm==1.0.11 in the active experiment environment.")
    weights = {}
    if args.weights_dir:
        directory = project_path(args.weights_dir)
        if not directory.is_dir():
            raise FileNotFoundError(f"Encoder weights directory not found: {directory}")
        weights = {name: str(directory / f"{name}.pt") for name in BACKBONES if (directory / f"{name}.pt").is_file()}
    plan = {"schema_version": 1, "manifest_fingerprint": manifest["fingerprint"], "pairs_fingerprint": pairs["fingerprint"],
            "recipe": recipe, "encoder_weights": weights, "variants": VARIANTS,
            "initial_jobs": [list(job) for job in training_jobs("all")]}
    with _suite_lock(output) as lock_fds:
        invoke = partial(_invoke, lock_fds=lock_fds)
        plan_path = output / "plan.json"
        if plan_path.is_file():
            if not args.resume:
                raise FileExistsError(f"V3 suite already exists: {output}. Use --resume.")
            if (_read_json(plan_path) != plan or load_manifest(output / "manifest.json")["fingerprint"] != manifest["fingerprint"]
                    or validate_pairs(output / "natural_frame_pairs.json", manifest)["fingerprint"] != pairs["fingerprint"]):
                raise ValueError("The saved recipe, variant settings or input fingerprints differ from this invocation.")
        else:
            if args.resume:
                raise FileNotFoundError(f"No V3 suite to resume: {output}.")
            if any(path.name != ".run.lock" for path in output.iterdir()):
                raise FileExistsError(f"Use an empty V3 output directory: {output}.")
            write_json(output / "manifest.json", manifest, atomic=True)
            write_json(output / "natural_frame_pairs.json", pairs, atomic=True)
            write_json(plan_path, plan, atomic=True)
        status_path = output / "status.json"
        state = _read_json(status_path) if status_path.exists() else {"training": {}, "evaluations": {}}
        seeds = SEEDS[:1] if args.stage == "pilot" else SEEDS
        for seed in seeds:
            for backbone in BACKBONES:
                checkpoints = [train_job(output, plan, state, backbone, seed, variant, args.device, invoke) for variant in VARIANTS]
                for evaluation in ("predictions", "natural"):
                    evaluate_job(output, plan, state, backbone, seed, checkpoints, args.device, evaluation, invoke)
                summarize(output, state, manifest["fingerprint"])
    print(f"Completed V3 {args.stage}. Results: {output / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "pilot"), default="all")
    parser.add_argument("--manifest", default="artifacts/ahu_grouped_seed42.json")
    parser.add_argument("--natural-pairs", default="runs/ahu_multibackbone_seed42/natural_frame_pairs.json")
    parser.add_argument("--data-root")
    parser.add_argument("--output", default="runs/ahu_v3")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--weights-dir")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    output = project_path(args.output)
    recipe = make_recipe(args.data_root, output / "manifest.json")
    jobs = training_jobs(args.stage)
    print(f"V3 {args.stage}: {len(jobs)} training runs, one at a time on {args.device}.", flush=True)
    if args.dry_run:
        print(f"Manifest: {project_path(args.manifest)}\nNatural pairs: {project_path(args.natural_pairs)}", flush=True)
        for index, (backbone, seed, variant) in enumerate(jobs, start=1):
            print(f"{index:02d} {backbone} / seed{seed} / {variant}", flush=True)
        return
    previous = signal.signal(signal.SIGTERM, _handle_termination)
    try:
        run_suite(args, output, recipe)
    except KeyboardInterrupt:
        print("V3 interrupted. Use the same output and --resume to continue.", file=sys.stderr)
        raise SystemExit(130)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"V3 stopped: {exc}\n")
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
