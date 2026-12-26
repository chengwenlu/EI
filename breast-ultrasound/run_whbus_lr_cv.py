"""Compare three WHBUS learning rates on the input study's fixed folds."""

import argparse
from collections import deque
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from backbone_specs import backbone_spec
from prepare_backbones import file_sha256
from run_backbone_queue import queue_lock, utc_now, write_csv, write_json
from run_pooling_ablation import device_lock
from run_whbus_input_cv import (BACKBONE, expected_settings, idle_gpu_uuids, make_jobs as input_jobs,
                                pinned_weights, prepare_folds, read_result, summarize_fold_metrics, training_args)
from training_config import WHBUS_INPUT_PROTOCOL, WHBUS_LR_PROTOCOL, training_defaults, whbus_lr_output
from whbus_folds import FOLDS


HERE = Path(__file__).resolve().parent
HEAD_RATES = (("low", 5e-5), ("reference", 1e-4), ("high", 3e-4))


def make_jobs(project):
    config = training_defaults("whbus", WHBUS_LR_PROTOCOL)
    frames, size, seed = (config[key] for key in ("num_frames", "image_size", "seed"))
    output = project / "breast-ultrasound/runs/whbus" / WHBUS_LR_PROTOCOL
    references = {job["fold"]: job for job in input_jobs(project)
                  if (job["num_frames"], job["image_size"]) == (frames, size)}
    if set(references) != set(FOLDS):
        raise ValueError("The final input settings do not match a complete input-study candidate.")
    jobs = []
    for fold in FOLDS:
        for candidate, rate in HEAD_RATES:
            reused = candidate == "reference"
            job = {"id": f"{candidate}_fold{fold}", "candidate": candidate, "fold": fold,
                   "input": f"t{frames}_s{size}", "num_frames": frames, "image_size": size,
                   "learning_rate": rate, "seed": seed, "reused": reused,
                   "protocol": WHBUS_INPUT_PROTOCOL if reused else WHBUS_LR_PROTOCOL,
                   "output": references[fold]["output"] if reused else str(whbus_lr_output(output, rate, fold, seed))}
            if reused:
                prior = expected_settings(references[fold])
                expected = expected_settings(dict(job, protocol=WHBUS_LR_PROTOCOL))
                deviations = [key for key in prior if key != "protocol" and prior[key] != expected.get(key)]
                if deviations:
                    raise ValueError(f"Cannot reuse the input-study reference with different settings: {deviations}.")
            jobs.append(job)
    return jobs


def report(jobs, runtime):
    runs = {}
    for job in jobs:
        result = read_result(job)
        if result is None:
            if job["reused"]:
                raise ValueError(f"Missing completed reference fold: {job['output']}")
            continue
        rate = expected_settings(job)["backbone_lr_multiplier"] * job["learning_rate"]
        runs[job["id"]] = dict(candidate=job["candidate"], head_lr=job["learning_rate"],
                               backbone_lr=float(f"{rate:.12g}"), reused=job["reused"], **result)
    groups = []
    for candidate, head_lr in HEAD_RATES:
        folds = [r for r in runs.values() if r["candidate"] == candidate]
        if folds:
            groups.append(dict(candidate=candidate, head_lr=head_lr, backbone_lr=folds[0]["backbone_lr"],
                               completed_folds=len(folds), planned_folds=len(FOLDS),
                               **summarize_fold_metrics(folds)))
    groups.sort(key=lambda g: (-g["completed_folds"], -g["accuracy_mean"], -g["macro_f1_mean"], -g["auc_mean"],
                               g["candidate"] != "reference"))
    reused_runs = sum(r["reused"] for r in runs.values())
    write_csv(runtime / "fold_results.csv", list(runs.values()))
    write_csv(runtime / "lr_results.csv", groups)
    write_json(runtime / "results.json", dict(updated_utc=utc_now(), completed_runs=len(runs), planned_runs=len(jobs),
               completed_new_runs=len(runs) - reused_runs, reused_runs=reused_runs, ranking_ready=len(runs) == len(jobs),
               selection_metric="accuracy", groups=groups, runs=list(runs.values())))
    return runs


def train_on_idle_gpus(project, jobs, runtime, manifest, weights, indices, parallel, controller, status):
    status_path = runtime / "status.json"
    root = project / "breast-ultrasound"
    done = report(jobs, runtime)
    pending = deque(job for job in jobs if job["id"] not in done)
    active = {}
    status["reused_runs"] = sum(result["reused"] for result in done.values())
    status["completed_runs"] = len(done) - status["reused_runs"]
    try:
        while pending or active:
            for gpu, (job, child, lease) in list(active.items()):
                return_code = child.poll()
                if return_code is None:
                    continue
                del active[gpu]
                lease.close()
                log = status["current"].pop(str(gpu))["log"]
                if return_code:
                    raise RuntimeError(f"{job['id']} failed. See {log}.")
                done = report(jobs, runtime)
                if job["id"] not in done:
                    raise RuntimeError(f"{job['id']} exited without a verified result. See {log}.")
                status["completed_runs"] = len(done) - status["reused_runs"]

            idle = idle_gpu_uuids(indices, require_all=False) if pending and len(active) < parallel else {}
            for gpu, uuid in idle.items():
                if not pending or len(active) >= parallel:
                    break
                if gpu in active:
                    continue
                with ExitStack() as lease:
                    try:
                        lock = lease.enter_context(device_lock(root, f"cuda:{gpu}"))
                    except RuntimeError:
                        continue  # Another project queue holds this device.
                    job = pending[0]
                    log = runtime / "logs" / f"{job['id']}.log"
                    log.parent.mkdir(exist_ok=True)
                    command = [sys.executable, "-u", str(HERE / "train.py"),
                               *training_args(project, job, manifest, weights), "--device", "cuda:0"]
                    if (Path(job["output"]) / "last.pt").is_file():
                        command.append("--resume")
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, PYTHONUNBUFFERED="1",
                               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="2")
                    options = {"pass_fds": (controller.fileno(), lock.fileno())} if sys.platform != "win32" else {}
                    with log.open("a", encoding="utf-8") as handle:
                        child = subprocess.Popen(command, cwd=str(project), env=env, stdout=handle,
                                                 stderr=subprocess.STDOUT, **options)
                    active[gpu] = (job, child, lease.pop_all())
                    pending.popleft()
                    status["current"][str(gpu)] = dict(job, pid=child.pid, log=str(log), started_utc=utc_now())
                    print(f"Starting {job['id']} on GPU {gpu}", flush=True)

            phase = "running" if active else "waiting_for_gpu" if pending else "completed"
            if phase == "waiting_for_gpu" and status["status"] != phase:
                print("Waiting for an idle GPU", flush=True)
            status.update(status=phase, pending_runs=len(pending), updated_utc=utc_now())
            write_json(status_path, status)
            if pending or active:
                time.sleep(15)
    finally:
        for _, _, lease in active.values():
            lease.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=HERE.parent)
    parser.add_argument("--devices", type=int, nargs="+", default=[2, 3, 0, 1], metavar="GPU_INDEX")
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--code-commit", default="unrecorded")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    if min(args.devices) < 0 or len(set(args.devices)) != len(args.devices) or not 1 <= args.parallel <= len(args.devices):
        parser.error("Choose distinct nonnegative GPU indices and a feasible parallel limit.")
    project = args.project_root.resolve()
    jobs = make_jobs(project)
    if args.plan_only:
        print(json.dumps(dict(devices=args.devices, parallel=args.parallel,
                              planned_new_runs=sum(not j["reused"] for j in jobs), jobs=jobs), indent=2))
        return

    artifacts = project / "breast-ultrasound/artifacts"
    runtime = artifacts / WHBUS_LR_PROTOCOL
    status_path = runtime / "status.json"
    manifest = runtime / "folds.json"
    with queue_lock(runtime / ".controller.lock", status_path) as controller:
        status = dict(pid=os.getpid(), status="preparing", started_utc=utc_now(), updated_utc=utc_now(),
                      planned_runs=sum(not j["reused"] for j in jobs), completed_runs=0, reused_runs=0,
                      devices=args.devices, parallel=args.parallel, current={})
        write_json(status_path, status)
        weights = pinned_weights(project)
        folds, fingerprints = prepare_folds(project, manifest)
        source = artifacts / WHBUS_INPUT_PROTOCOL / "folds.json"
        if json.loads(source.read_text(encoding="utf-8")) != folds:
            raise ValueError("The learning-rate study requires the same three folds as the input study.")
        for job in jobs:
            job["data_fingerprint"] = fingerprints[job["fold"]]
        code_files = sorted(HERE.glob("*.py")) + sorted((HERE / "configs").glob("*.json"))
        plan = dict(protocol=WHBUS_LR_PROTOCOL, jobs=jobs, folds=folds, code_commit=args.code_commit,
                    weights_sha256=backbone_spec(BACKBONE)["sha256"], devices=args.devices, parallel=args.parallel,
                    code_files={p.relative_to(HERE).as_posix(): file_sha256(p) for p in code_files})
        plan_path = runtime / "plan.json"
        if plan_path.is_file() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
            raise ValueError("Resume with the same learning-rate plan and code snapshot.")
        write_json(plan_path, plan)
        train_on_idle_gpus(project, jobs, runtime, manifest, weights, args.devices, args.parallel, controller, status)
        status.update(status="completed", pending_runs=0, updated_utc=utc_now(), finished_utc=utc_now())
        write_json(status_path, status)


if __name__ == "__main__":
    main()
