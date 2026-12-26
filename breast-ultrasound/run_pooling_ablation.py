"""Serial MC3-18 ablation with paired comparisons against the two existing baselines."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from backbone_specs import backbone_spec
from prepare_backbones import file_sha256
from run_backbone_queue import (METRICS, checked_summary, make_plan, queue_lock, utc_now,
                                verify_predictions, write_csv, write_json)
from training_config import training_defaults


HERE = Path(__file__).resolve().parent
MC3_SHA256 = "a90a0ba35ca1242d15b77511ff28bfb29cc596988b5ea36081042f8e2f54212b"


def pooling_plan(project):
    baselines = make_plan(project, backbones=("mc3_18",))
    jobs = []
    for pooling in ("lateral", "support", "both"):
        for baseline in baselines:
            output = Path(baseline["output"]).parents[1] / "pooling_v1" / f"mc3_18_{pooling}_seed42"
            jobs.append(dict(baseline, pooling=pooling, id=baseline["id"] + "__" + pooling, output=str(output)))
    return baselines, jobs


def read_run(job):
    summary = checked_summary(job)
    if not summary or summary["status"] != "completed":
        return None
    path = Path(job["output"])
    model = json.loads((path / "model.json").read_text())
    if model.get("weights_sha256") != MC3_SHA256:
        raise ValueError(f"MC3-18 initialization differs: {path}")
    # The historical config may list additional planned repetitions, but the
    # seed of this particular run and all numerical training settings must match.
    expected = training_defaults(job["dataset"], "backbone_v1")
    expected.update(backbone="mc3_18", pooling=job.get("pooling", "mean"),
                    normalization=backbone_spec("mc3_18")["normalization"])
    actual = {"pooling": "mean", **summary["config"]}
    changed = [key for key, val in expected.items() if key != "comparison_seeds" and actual.get(key) != val]
    if changed:
        raise ValueError(f"Different training settings at {path}: {changed}")
    metrics = verify_predictions(job, summary)
    with (path / "val_predictions.csv").open(encoding="utf-8", newline="") as handle:
        decisions = {row["sample_id"]: (int(row["target"]), int(row["prediction"])) for row in csv.DictReader(handle)}
    (_, fp), (fn, _) = summary["best_validation"]["confusion_matrix"]
    return dict(dataset=job["dataset"], pooling=expected["pooling"], seed=job["seed"],
                best_epoch=summary["best_epoch"], fp=fp, fn=fn, **metrics), decisions


def paired_changes(base, current):
    if {k: v[0] for k, v in base.items()} != {k: v[0] for k, v in current.items()}:
        raise ValueError("Cannot compare different videos or labels.")
    changes = dict(corrected_fp=0, new_fp=0, corrected_fn=0, new_fn=0)
    for key, (target, before) in base.items():
        after = current[key][1]
        if before != after:
            changes[("corrected_" if after == target else "new_") + ("fn" if target else "fp")] += 1
    return changes


def report(baselines, jobs, runtime):
    references, rows = {}, []
    for job in baselines + jobs:
        result = read_run(job)
        if result is None:
            if "pooling" not in job:
                raise ValueError(f"Missing completed MC3 baseline: {job['output']}")
            continue
        row, decisions = result
        if "pooling" not in job:
            references[job["dataset"]] = result
        base, base_decisions = references[job["dataset"]]
        delta = {"delta_" + metric + "_pp": 100 * (row[metric] - base[metric]) for metric in METRICS}
        rows.append({**row, **delta, **paired_changes(base_decisions, decisions)})
    write_csv(runtime / "comparison.csv", rows)
    write_json(runtime / "comparison.json", {"updated_utc": utc_now(), "runs": rows})
    return {(row["dataset"], row["pooling"]) for row in rows}


def wait_for_backbones(path, status, status_path):
    """An upstream error stops this study. Never start alongside the backbone queue."""
    while True:
        previous = json.loads(path.read_text())
        if previous["status"] == "completed" and previous["completed_runs"] == previous["planned_runs"] == 12:
            # The upstream process writes its terminal status just before the final report.
            if sys.platform == "linux":
                for _ in range(30):
                    if not (Path("/proc") / str(previous["pid"])).exists():
                        break
                    time.sleep(1)
            return
        if previous["status"] != "running":
            raise RuntimeError(f"Backbone study is not running or complete: {path}")
        if sys.platform == "linux" and not (Path("/proc") / str(previous["pid"])).exists():
            raise RuntimeError("The upstream controller exited before marking the queue complete.")
        status.update(status="waiting_for_backbones", backbone_runs_done=previous["completed_runs"],
                      updated_utc=utc_now())
        write_json(status_path, status)
        time.sleep(30)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=HERE.parent)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--code-commit", default="unrecorded")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--after-backbones", action="store_true",
                        help="Wait for all 12 baseline runs before taking the shared training lock.")
    args = parser.parse_args(argv)
    project = args.project_root.resolve()
    root = project / "breast-ultrasound"
    runtime = root / "artifacts/pooling_v1_seed42_queue"
    upstream = root / "artifacts/backbone_v1_seed42_queue"
    baselines, jobs = pooling_plan(project)
    if args.plan_only:
        print(json.dumps(dict(reused=baselines, planned=jobs), indent=2))
        return
    weights = root / "artifacts/torch/hub/checkpoints" / backbone_spec("mc3_18")["url"].rsplit("/", 1)[1]
    if file_sha256(weights) != MC3_SHA256:
        raise ValueError("The cached K400 weights differ from the audited MC3-18 checkpoint.")
    sources = sorted(HERE.glob("*.py")) + sorted((HERE / "configs").glob("*.json"))
    plan = dict(jobs=jobs, baselines=baselines, device=args.device, code_commit=args.code_commit,
                weights_sha256=MC3_SHA256, code_files={p.relative_to(HERE).as_posix(): file_sha256(p) for p in sources})
    status_path = runtime / "status.json"
    with queue_lock(runtime / ".controller.lock", status_path) as controller:
        previous = runtime / "plan.json"
        if previous.exists() and json.loads(previous.read_text()) != plan:
            raise ValueError("Refusing to resume the ablation with a different plan or code snapshot.")
        write_json(previous, plan)
        done = report(baselines, jobs, runtime)
        status = dict(pid=os.getpid(), planned_runs=len(jobs), completed_runs=len(done) - len(baselines),
                      status="starting", current=None, started_utc=utc_now())
        write_json(status_path, status)
        if args.after_backbones:
            wait_for_backbones(upstream / "status.json", status, status_path)
        with queue_lock(root / "runs/.backbone_v1_queue.lock") as lock:
            options = {"pass_fds": (controller.fileno(), lock.fileno())} if sys.platform != "win32" else {}
            env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1")
            for job in jobs:
                key = job["dataset"], job["pooling"]
                if key in done:
                    continue
                command = [sys.executable, "-u", str(HERE / "train.py"), "--dataset", job["dataset"],
                           "--protocol", "backbone_v1", "--backbone", job["backbone"], "--seed", str(job["seed"]),
                           "--pooling", job["pooling"], "--output", job["output"], "--data-root", job["data_root"],
                           "--weights-path", str(weights), "--device", args.device]
                if (Path(job["output"]) / "last.pt").is_file():
                    command.append("--resume")
                log = runtime / "logs" / (job["id"] + ".log")
                log.parent.mkdir(exist_ok=True)
                print(f"Starting {job['id']}", flush=True)
                with log.open("a", encoding="utf-8") as handle:
                    child = subprocess.Popen(command, cwd=str(project), stdout=handle, stderr=subprocess.STDOUT,
                                             env=env, **options)
                    status.update(status="running", current=dict(job, pid=child.pid, log=str(log), command=command),
                                  updated_utc=utc_now())
                    write_json(status_path, status)
                    if child.wait():
                        raise RuntimeError(f"Training failed, see {log}")
                done = report(baselines, jobs, runtime)
                if key not in done:
                    raise RuntimeError(f"Missing verified result: {log}")
                status.update(completed_runs=len(done) - len(baselines), current=None, updated_utc=utc_now())
                write_json(status_path, status)
            status.update(status="completed", finished_utc=utc_now())
            write_json(status_path, status)


if __name__ == "__main__":
    main()
