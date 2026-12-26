"""Run the four TSM-ResNet50 input configurations on the same three WHBUS folds."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
from threading import Event, Lock

from backbone_specs import backbone_spec
from dataset import load_datasets, split_audit_fields
from prepare_backbones import file_sha256
from run_backbone_queue import METRICS, queue_lock, utc_now, verify_predictions, write_csv, write_json
from run_pooling_ablation import device_lock
from train import selection_score
from training_config import WHBUS_INPUT_PROTOCOL, training_defaults, whbus_input_output
from whbus_folds import FOLDS, fold_records, make_fold_manifest


HERE = Path(__file__).resolve().parent
BACKBONE = "tsm_resnet50"
SEED = 42
INPUTS = ((16, 112), (16, 224), (32, 112), (32, 224))


def make_jobs(project):
    output = project / "breast-ultrasound/runs/whbus" / WHBUS_INPUT_PROTOCOL
    return [
        {"id": f"t{frames}_s{size}_fold{fold}", "input": f"t{frames}_s{size}", "fold": fold,
         "num_frames": frames, "image_size": size,
         "output": str(whbus_input_output(output, frames, size, fold, SEED))}
        for frames, size in INPUTS for fold in FOLDS
    ]


def pinned_weights(project):
    spec = backbone_spec(BACKBONE)
    weights = project / "breast-ultrasound/artifacts/torch/hub/checkpoints" / spec["url"].rsplit("/", 1)[1]
    if file_sha256(weights) != spec["sha256"]:
        raise ValueError("The TSM checkpoint must match the pinned Kinetics-400 RGB weights.")
    return weights


def expected_settings(job):
    config = training_defaults("whbus", job.get("protocol", WHBUS_INPUT_PROTOCOL))
    config.update(dataset="whbus", seed=job.get("seed", SEED), fold=job["fold"], num_frames=job["num_frames"],
                  image_size=job["image_size"], normalization=backbone_spec(BACKBONE)["normalization"])
    if "learning_rate" in job:
        config["learning_rate"] = job["learning_rate"]
    return config


def training_args(project, job, manifest, weights):
    config = expected_settings(job)
    args = ["--dataset", "whbus", "--protocol", config["protocol"], "--backbone", BACKBONE,
            "--data-root", str(project / "dataset/WHBUS"), "--weights-path", str(weights),
            "--seed", str(config["seed"]), "--fold-manifest", str(manifest), "--fold", str(job["fold"]),
            "--num-frames", str(job["num_frames"]), "--image-size", str(job["image_size"]),
            "--batch-size", str(config["batch_size"]), "--selection-metric", config["selection_metric"],
            "--output", job["output"]]
    if "learning_rate" in job:
        args += ["--learning-rate", str(config["learning_rate"])]
    return args


def prepare_folds(project, manifest):
    official_training, _, audit = load_datasets("whbus", project / "dataset/WHBUS")
    plan = make_fold_manifest(audit)
    if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")) != plan:
        raise ValueError("The persisted fold manifest differs from the official training partition.")
    write_json(manifest, plan)
    fingerprints = {fold: split_audit_fields("whbus", fold_records(official_training.records, plan, fold))["fingerprint"]
                    for fold in FOLDS}
    return plan, fingerprints


def read_result(job):
    output = Path(job["output"])
    path = output / "summary.json"
    if not path.is_file():
        return None
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary["status"] != "completed":
        return None
    reference = expected_settings(job)
    if any(summary["config"].get(key) != value for key, value in reference.items()):
        raise ValueError(f"Unexpected training settings: {output}")
    metadata = json.loads((output / "model.json").read_text(encoding="utf-8"))
    if (summary["data_fingerprint"] != job["data_fingerprint"]
            or metadata["weights_sha256"] != backbone_spec(BACKBONE)["sha256"]
            or summary["selection_metric"] != "accuracy" or not (output / "best.pt").is_file()):
        raise ValueError(f"Fold fingerprint, weights or ACC checkpoint does not match the plan: {output}")

    def history_score(row):
        metrics = {key: float(row[f"val_{key}"]) for key in ("accuracy", "macro_f1", "auc", "loss")}
        return selection_score(metrics, "accuracy")

    with (output / "history.csv").open(encoding="utf-8", newline="") as handle:
        history = list(csv.DictReader(handle))
    selected = max(history, key=history_score)
    if (len(history) != summary["completed_epochs"] or int(selected["epoch"]) != summary["best_epoch"]
            or history_score(selected) != selection_score(summary["best_validation"], "accuracy")):
        raise ValueError(f"The saved checkpoint is not the highest-accuracy epoch: {output}")
    return dict(input=job["input"], fold=job["fold"], num_frames=job["num_frames"], image_size=job["image_size"],
                best_epoch=summary["best_epoch"], completed_epochs=summary["completed_epochs"],
                **verify_predictions(job, summary), output=str(output))


def summarize_fold_metrics(group):
    result = {}
    for metric in METRICS:
        values = [run[metric] for run in group]
        result[f"{metric}_mean"] = mean(values)
        result[f"{metric}_std"] = stdev(values) if len(values) > 1 else None
    return result


def report(jobs, runtime):
    done = {}
    for job in jobs:
        result = read_result(job)
        if result is not None:
            done[job["id"]] = result
    groups = []
    for frames, size in INPUTS:
        group = [r for r in done.values() if (r["num_frames"], r["image_size"]) == (frames, size)]
        if not group:
            continue
        row = dict(input=group[0]["input"], num_frames=frames, image_size=size, completed_folds=len(group),
                   planned_folds=len(FOLDS))
        row.update(summarize_fold_metrics(group))
        groups.append(row)
    groups.sort(key=lambda r: (-r["completed_folds"], -r["accuracy_mean"], -r["macro_f1_mean"], -r["auc_mean"],
                               r["num_frames"] * r["image_size"] ** 2))
    write_csv(runtime / "fold_results.csv", list(done.values()))
    write_csv(runtime / "input_results.csv", groups)
    write_json(runtime / "results.json", dict(updated_utc=utc_now(), completed_runs=len(done), planned_runs=len(jobs),
               ranking_ready=len(done) == len(jobs), selection_metric="accuracy", groups=groups, runs=list(done.values())))
    return done


def idle_gpu_uuids(indices, *, require_all=True):
    listed = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"], text=True)
    compute = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True)
    occupied = {line.strip() for line in compute.splitlines()}
    available, installed = {}, set()
    for line in listed.splitlines():
        index, uuid, used = (part.strip() for part in line.split(","))
        installed.add(int(index))
        if int(used) < 100 and uuid not in occupied:
            available[int(index)] = uuid
    if not set(indices) <= installed:
        raise ValueError(f"GPU indices on this host: {sorted(installed)}.")
    if require_all and not set(indices) <= available.keys():
        raise RuntimeError(f"Requested GPU is occupied. Idle GPU indices: {sorted(available)}.")
    return {index: available[index] for index in indices if index in available}


def run_lanes(project, jobs, runtime, fold_path, weights, device_locks, controller, status):
    status_path = runtime / "status.json"
    report_lock = Lock()
    stop = Event()
    done = report(jobs, runtime)
    status.update(completed_runs=len(done), status="running", updated_utc=utc_now())
    write_json(status_path, status)
    indices = list(device_locks)
    pending = [job for job in jobs if job["id"] not in done]
    pending.sort(key=lambda job: job["num_frames"] * job["image_size"] ** 2)
    # Prioritize lightweight runs and interleave equal setups between the devices.
    assignments = {index: pending[lane::len(indices)] for lane, index in enumerate(indices)}
    gpu_uuids = idle_gpu_uuids([index for index, lane in assignments.items() if lane])

    def run_lane(index, lane):
        if not lane:
            return
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_uuids[index], PYTHONUNBUFFERED="1",
                   OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="2")
        options = {"pass_fds": (controller.fileno(), device_locks[index].fileno())} if sys.platform != "win32" else {}
        for job in lane:
            if stop.is_set():
                return
            command = [sys.executable, "-u", str(HERE / "train.py"),
                       *training_args(project, job, fold_path, weights), "--device", "cuda:0"]
            if (Path(job["output"]) / "last.pt").is_file():
                command.append("--resume")
            log = runtime / "logs" / f"{job['id']}.log"
            log.parent.mkdir(exist_ok=True)
            print(f"Starting {job['id']} on GPU {index}", flush=True)
            with log.open("a", encoding="utf-8") as handle:
                child = subprocess.Popen(command, cwd=str(project), env=env, stdout=handle,
                                         stderr=subprocess.STDOUT, **options)
                with report_lock:
                    status["current"][str(index)] = dict(job, pid=child.pid, log=str(log), started_utc=utc_now())
                    status["updated_utc"] = utc_now()
                    write_json(status_path, status)
                if child.wait():
                    raise RuntimeError(f"{job['id']} failed. See {log}.")
            with report_lock:
                complete = report(jobs, runtime)
                if job["id"] not in complete:
                    raise RuntimeError(f"{job['id']} exited without a verified result. See {log}.")
                status["current"].pop(str(index))
                status.update(completed_runs=len(complete), updated_utc=utc_now())
                write_json(status_path, status)

    with ThreadPoolExecutor(max_workers=len(indices)) as pool:
        futures = [pool.submit(run_lane, index, lane) for index, lane in assignments.items()]
        for future in as_completed(futures):
            try:
                future.result()
            except Exception:
                stop.set()
                raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=HERE.parent)
    parser.add_argument("--devices", type=int, nargs="+", default=[2, 3], metavar="GPU_INDEX")
    parser.add_argument("--code-commit", default="unrecorded")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    if min(args.devices) < 0 or len(set(args.devices)) != len(args.devices):
        parser.error("Choose distinct nonnegative GPU indices.")
    project = args.project_root.resolve()
    jobs = make_jobs(project)
    if args.plan_only:
        print(json.dumps({"devices": args.devices, "planned_runs": len(jobs), "jobs": jobs}, indent=2))
        return

    root = project / "breast-ultrasound"
    runtime = root / "artifacts" / WHBUS_INPUT_PROTOCOL
    status_path = runtime / "status.json"
    manifest = runtime / "folds.json"
    with queue_lock(runtime / ".controller.lock", status_path) as controller, ExitStack() as locks:
        status = dict(pid=os.getpid(), status="preparing", started_utc=utc_now(), updated_utc=utc_now(),
                      planned_runs=len(jobs), completed_runs=0, devices=args.devices, current={})
        write_json(status_path, status)
        gpu_locks = {index: locks.enter_context(device_lock(root, f"cuda:{index}")) for index in sorted(args.devices)}
        weights = pinned_weights(project)
        fold_plan, fingerprints = prepare_folds(project, manifest)
        for job in jobs:
            job["data_fingerprint"] = fingerprints[job["fold"]]
        code_files = sorted(HERE.glob("*.py")) + sorted((HERE / "configs").glob("*.json"))
        plan = dict(protocol=WHBUS_INPUT_PROTOCOL, jobs=jobs, code_commit=args.code_commit, devices=args.devices,
                    folds=fold_plan, weights_sha256=backbone_spec(BACKBONE)["sha256"],
                    code_files={p.relative_to(HERE).as_posix(): file_sha256(p) for p in code_files})
        plan_path = runtime / "plan.json"
        if plan_path.is_file() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
            raise ValueError("The WHBUS input study must resume with the same plan and code snapshot.")
        write_json(plan_path, plan)
        run_lanes(project, jobs, runtime, manifest, weights, gpu_locks, controller, status)
        status.update(status="completed", updated_utc=utc_now(), finished_utc=utc_now())
        write_json(status_path, status)


if __name__ == "__main__":
    main()
