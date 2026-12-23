"""Run the grouped AHU backbone comparison on one device, one job at a time."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import csv
from functools import partial
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from ahu.common import PROJECT_ROOT, load_config, project_path, write_json
from ahu.constants import BACKBONES, TIMM_WEIGHTS
from ahu.metadata import load_manifest


PILOT_BACKBONES = BACKBONES[:2]
ORIGINAL_POOLING = ("attention", "redundancy_attention")
PILOT_POOLING = (*ORIGINAL_POOLING, "group_attention")


def training_jobs(stage: str) -> list[tuple[str, str]]:
    if stage == "extend-v2":
        return [(backbone, "group_attention") for backbone in BACKBONES if backbone not in PILOT_BACKBONES]
    backbones = PILOT_BACKBONES if stage == "pilot" else BACKBONES
    return [(backbone, pooling) for backbone in backbones
            for pooling in (PILOT_POOLING if backbone in PILOT_BACKBONES else ORIGINAL_POOLING)]


def recipe_for(data_root, manifest_path) -> dict:
    config = load_config("configs/baseline.yaml")
    if data_root is not None:
        config["data"]["root"] = data_root
    config["data"].update(root=str(project_path(config["data"]["root"])), manifest=str(manifest_path))
    config["model"].update(redundancy_threshold=0.90, redundancy_strength=0.5, redundancy_learnable=True,
                           redundancy_semantic=True, group_visual_threshold=0.90, group_class_threshold=0.95)
    config["train"].update(encoder_policy="full", selection_metric="top1", early_stopping_patience=0)
    del config["train"]["device"], config["train"]["output"]
    return config


@contextmanager
def _suite_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"An experiment launcher already holds {root}.") from exc
        # On POSIX the child can hold the same lock if the launcher is killed.
        yield () if os.name == "nt" else (handle.fileno(),)


def _invoke(arguments: list[str], log: Path, *, lock_fds=()) -> None:
    command = [sys.executable, "-u", *arguments]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    with log.open("a", encoding="utf-8") as handle:
        handle.write(f"\n{json.dumps(command, ensure_ascii=False)}\n")
        handle.flush()
        with subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf-8", errors="replace", env=env, start_new_session=os.name == "posix",
                              pass_fds=lock_fds) as process:
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    handle.write(line)
                    handle.flush()
                status = process.wait()
            except BaseException:
                if process.poll() is None:
                    if os.name == "posix":
                        try:
                            os.killpg(process.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                    else:
                        process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        if os.name == "posix":
                            os.killpg(process.pid, signal.SIGKILL)
                        else:
                            process.kill()
                raise
    if status:
        raise RuntimeError(f"{arguments[0]} exited with status {status}. See {log}.")


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _finished_training(directory: Path) -> bool:
    if not all((directory / name).is_file() for name in ("training_summary.json", "config.json", "manifest.json", "best.pt", "last.pt", "metrics.json", "predictions.csv")):
        return False
    summary = _read_json(directory / "training_summary.json")
    return summary.get("status") == "completed"


def _finished_report(directory: Path, protocol: str) -> bool:
    files = ("summary.json", "prediction_changes.png") if protocol == "predictions" else ("summary.json",)
    return all((directory / name).is_file() for name in files)


def _record_state(suite: Path, state: dict, record: dict, status: str) -> None:
    record["status"] = status
    write_json(suite / "status.json", state, atomic=True)


def _run_step(suite, state, record, directory, command, complete, invoke):
    _record_state(suite, state, record, "running")
    try:
        invoke(command, directory.with_suffix(".log"))
        if not complete(directory):
            raise RuntimeError(f"Incomplete results after {command[0]}. See {directory.with_suffix('.log')}.")
    except KeyboardInterrupt:
        _record_state(suite, state, record, "interrupted")
        raise
    except Exception:
        _record_state(suite, state, record, "failed")
        raise
    _record_state(suite, state, record, "completed")


def _attempt(base: Path, record: dict) -> Path:
    return base / f"attempt-{record['attempt']:03d}"


def _next_attempt(base: Path, record: dict) -> Path:
    while _attempt(base, record).exists():
        record["attempt"] += 1
    return _attempt(base, record)


def _train(suite, plan, state, backbone, pooling, device, invoke):
    name = f"{backbone}/{pooling}"
    base = suite / "models" / backbone / pooling
    base.mkdir(parents=True, exist_ok=True)
    record = state["training"].setdefault(name, {"attempt": 1})
    directory = _attempt(base, record)
    if _finished_training(directory):
        _record_state(suite, state, record, "completed")
        print(f"Skipping completed training {name}.", flush=True)
        return directory / "best.pt"
    if record.get("status") == "completed":
        raise RuntimeError(f"Completed training files are missing for {name}: {directory}")

    if (directory / "last.pt").is_file():
        command = ["train.py", "--resume", str(directory / "last.pt"), "--manifest", str(suite / "manifest.json"), "--device", device]
    else:
        directory = _next_attempt(base, record)
        config = copy.deepcopy(plan["recipe"])
        config["model"].update(backbone=backbone, pooling=pooling, encoder_weights=plan["encoder_weights"].get(backbone))
        config["train"].update(output=str(directory), device=device)
        config_path = directory.with_suffix(".json")
        write_json(config_path, config, atomic=True)
        command = ["train.py", "--config", str(config_path)]
    print(f"Training {name} on {device}.", flush=True)
    _run_step(suite, state, record, directory, command, _finished_training, invoke)
    return directory / "best.pt"


def _evaluate(suite, plan, state, backbone, modes, checkpoints, device, protocol, invoke):
    variant = "three_modes" if len(modes) == 3 else "two_modes"
    name = f"{backbone}/{variant}/{protocol}"
    base = suite / "evaluations" / name
    base.mkdir(parents=True, exist_ok=True)
    record = state["evaluations"].setdefault(name, {"attempt": 1, "protocol": protocol})
    directory = _attempt(base, record)
    if _finished_report(directory, protocol):
        _record_state(suite, state, record, "completed")
        print(f"Skipping completed evaluation {name}.", flush=True)
        return
    if record.get("status") == "completed":
        raise RuntimeError(f"Completed evaluation files are missing for {name}: {directory}")

    directory = _next_attempt(base, record)
    command = ["analyze_redundancy.py", protocol, "--manifest", str(suite / "manifest.json"),
               "--data-root", plan["recipe"]["data"]["root"], "--device", device, "--output", str(directory)]
    for path in checkpoints:
        command.extend(["--checkpoint", str(path)])
    if protocol == "natural":
        command.extend(["--pairs", str(suite / "natural_frame_pairs.json")])
    print(f"Evaluating {name} on {device}.", flush=True)
    _run_step(suite, state, record, directory, command, lambda path: _finished_report(path, protocol), invoke)


def _summarize(suite: Path, fingerprint: str, state: dict) -> None:
    reports, rows = {}, []
    metrics = ("top1", "top3", "macro_f1", "prediction_flip_rate", "originally_correct", "correct_to_wrong_count", "correct_to_wrong_rate")
    for name, record in state["evaluations"].items():
        if record.get("status") != "completed":
            continue
        path = _attempt(suite / "evaluations" / name, record) / "summary.json"
        report = _read_json(path)
        if report["manifest_fingerprint"] != fingerprint:
            raise ValueError(f"Evaluation belongs to another manifest: {path}")
        reports[name] = str(path.relative_to(suite))
        if record["protocol"] == "predictions":
            for model in report["models"]:
                for condition in model["conditions"]:
                    rows.append({"comparison": name, "backbone": model["backbone"], "pooling": model["pooling"],
                                 "num_samples": model["num_samples"], "extra_copies": condition["extra_copies"],
                                 **{metric: condition[metric] for metric in metrics}})
    path = suite / "results.csv"
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["comparison", "backbone", "pooling", "num_samples", "extra_copies", *metrics])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    write_json(suite / "summary.json", {"manifest_fingerprint": fingerprint, "reports": reports}, atomic=True)


def _run_suite(args, output: Path, recipe: dict, jobs: list[tuple[str, str]]) -> None:
    manifest = load_manifest(project_path(args.manifest))
    protocol = manifest["split_protocol"]
    if protocol.get("grouping") != "decoded_exact_frame_connected_components" or protocol.get("cross_split_duplicate_hashes") != 0:
        raise ValueError("The suite requires a grouped AHU manifest. Generate it with prepare_data.py --grouped-from.")
    if not Path(recipe["data"]["root"]).is_dir():
        raise FileNotFoundError(f"AHU data directory not found: {recipe['data']['root']}")
    if any(backbone in TIMM_WEIGHTS for backbone, _ in jobs) and importlib.util.find_spec("timm") is None:
        raise RuntimeError("Install timm==1.0.11 in the active environment before running the full suite.")
    weights = {}
    if args.weights_dir:
        weights_dir = project_path(args.weights_dir)
        if not weights_dir.is_dir():
            raise FileNotFoundError(f"Encoder weights directory not found: {weights_dir}")
        weights = {name: str(weights_dir / f"{name}.pt") for name in BACKBONES if (weights_dir / f"{name}.pt").is_file()}
    plan = {"schema_version": 1, "manifest_fingerprint": manifest["fingerprint"], "recipe": recipe,
            "encoder_weights": weights, "initial_jobs": [list(job) for job in training_jobs("all")]}
    by_backbone = {}
    for backbone, pooling in jobs:
        by_backbone.setdefault(backbone, []).append(pooling)
    plan_path, snapshot, status_path = (output / name for name in ("plan.json", "manifest.json", "status.json"))
    with _suite_lock(output) as lock_fds:
        invoke = partial(_invoke, lock_fds=lock_fds)
        if plan_path.is_file():
            if not args.resume:
                raise FileExistsError(f"Experiment suite already exists: {output}. Use --resume.")
            if _read_json(plan_path) != plan or load_manifest(snapshot)["fingerprint"] != manifest["fingerprint"]:
                raise ValueError("The saved experiment settings, weights or manifest differ from this invocation.")
        else:
            if args.resume or args.stage == "extend-v2":
                raise FileNotFoundError(f"No experiment suite to resume: {output}.")
            if any(path.name != ".run.lock" for path in output.iterdir()):
                raise FileExistsError(f"The suite needs an empty output directory: {output}.")
            write_json(snapshot, manifest, atomic=True)
            write_json(plan_path, plan, atomic=True)

        state = _read_json(status_path) if status_path.exists() else {"training": {}, "evaluations": {}}
        if args.stage == "extend-v2":
            if any(state["training"].get(f"{backbone}/{pooling}", {}).get("status") != "completed"
                   for backbone, pooling in training_jobs("all")):
                raise ValueError("Complete the 18 initial training jobs before extending the new module.")
        for backbone, requested_modes in by_backbone.items():
            modes = PILOT_POOLING if args.stage == "extend-v2" else tuple(requested_modes)
            checkpoints = [_train(output, plan, state, backbone, pooling, args.device, invoke) for pooling in modes]
            _evaluate(output, plan, state, backbone, modes, checkpoints, args.device, "predictions", invoke)
            if "group_attention" in modes:
                _evaluate(output, plan, state, backbone, modes, checkpoints, args.device, "natural", invoke)
            _summarize(output, manifest["fingerprint"], state)
    print(f"Completed {args.stage}. Results: {output / 'results.csv'}", flush=True)


def _handle_termination(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "pilot", "extend-v2"), default="all")
    parser.add_argument("--manifest", default="artifacts/ahu_grouped_seed42.json")
    parser.add_argument("--data-root")
    parser.add_argument("--output", default="runs/ahu_multibackbone_seed42")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--weights-dir", help="Use local full encoder state dicts named <backbone>.pt when present")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    output = project_path(args.output)
    jobs = training_jobs(args.stage)
    recipe = recipe_for(args.data_root, output / "manifest.json")
    print(f"{args.stage}: {len(jobs)} training runs, one at a time on {args.device}.", flush=True)
    if args.dry_run:
        print(f"Manifest: {project_path(args.manifest)}", flush=True)
        print(f"Recipe: {recipe['train']['epochs']} epochs, seed {recipe['train']['seed']}, select by {recipe['train']['selection_metric']}.", flush=True)
        for number, (backbone, pooling) in enumerate(jobs, start=1):
            print(f"{number:02d} {backbone} / {pooling}", flush=True)
        return
    previous_handler = signal.signal(signal.SIGTERM, _handle_termination)
    try:
        _run_suite(args, output, recipe, jobs)
    except KeyboardInterrupt:
        print("Experiment interrupted. Check status.json and use --resume to continue.", file=sys.stderr)
        raise SystemExit(130)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Experiment stopped: {exc}\n")
    finally:
        signal.signal(signal.SIGTERM, previous_handler)


if __name__ == "__main__":
    main()
