"""Run official-split backbone experiments one at a time, with restartable state."""

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from backbone_specs import BACKBONES, OFFICIAL_FINGERPRINTS, backbone_spec
from prepare_backbones import file_sha256


HERE = Path(__file__).resolve().parent
METRICS = ("auc", "accuracy", "macro_f1", "balanced_accuracy", "sensitivity", "specificity")
TRAINING_CODE_FILES = ("train.py", "dataset.py", "models.py", "evidence_pooling.py", "training_config.py", "backbone_specs.py",
                       "configs/backbone_v1.json", "configs/whbus_v1.json")


def compatible_training_plan(previous, current):
    """Controller/check fixes may resume; training, task or weight changes may not."""
    if any(previous.get(key) != current.get(key) for key in ("protocol", "jobs", "device", "weights_sha256")):
        return False
    before, after = previous.get("code_files", {}), current.get("code_files", {})
    return all(name in before and name in after and before[name] == after[name] for name in TRAINING_CODE_FILES)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


@contextmanager
def queue_lock(path, status_path=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        try:
            if sys.platform == "win32":
                import msvcrt
                if handle.tell() == 0:
                    handle.write(b"0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another backbone queue or its child is active: {path}") from exc
        try:
            yield handle
        except BaseException as error:
            if status_path and status_path.exists():
                try:
                    status = json.loads(status_path.read_text())
                    if status.get("pid") == os.getpid():
                        status.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                                      updated_utc=utc_now(), error=str(error))
                        write_json(status_path, status)
                except (OSError, ValueError):
                    pass
            raise


def make_plan(project_root, backbones=BACKBONES, datasets=("whbus", "miccai-buv"), seeds=(42,)):
    jobs = []
    for seed in seeds:
        for backbone in backbones:
            for dataset in datasets:
                identity = f"{dataset}__{backbone}__seed{seed}"
                output = project_root / "breast-ultrasound/runs" / dataset / "backbone_v1" / f"{backbone}_seed{seed}"
                data = project_root / "dataset" / ("WHBUS" if dataset == "whbus" else "MICCAI-BUV/extracted")
                jobs.append({"id": identity, "dataset": dataset, "backbone": backbone, "seed": seed,
                             "output": str(output), "data_root": str(data)})
    return jobs


def checked_summary(job):
    path = Path(job["output"]) / "summary.json"
    if not path.exists():
        return None
    summary = json.loads(path.read_text(encoding="utf-8"))
    config = summary["config"]
    expected = {"dataset": job["dataset"], "backbone": job["backbone"], "seed": job["seed"], "protocol": "backbone_v1"}
    if (any(config.get(key) != value for key, value in expected.items())
            or config.get("pooling", "mean") != job.get("pooling", "mean")):
        raise ValueError(f"Run identity mismatch: {path}")
    if summary["data_fingerprint"] != OFFICIAL_FINGERPRINTS[job["dataset"]] or config.get("protocol_overrides"):
        raise ValueError(f"Run does not match the fixed official-split comparison protocol: {path}")
    return summary


def verify_predictions(job, summary):
    output = Path(job["output"])
    data = json.loads((output / "data.json").read_text(encoding="utf-8"))
    expected = {row["sample_id"]: row["target"] for row in data["manifest"]["splits"]["val"]}
    with (output / "val_predictions.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    actual = {row["sample_id"]: int(row["target"]) for row in rows}
    if len(rows) != len(actual) or actual != expected or data["fingerprint"] != summary["data_fingerprint"]:
        raise ValueError(f"Prediction sample IDs or labels differ from the official validation manifest: {output}")
    matrix = [[0, 0], [0, 0]]
    positives, negatives = [], []
    for row in rows:
        benign, malignant = float(row["p_benign"]), float(row["p_malignant"])
        if not all(math.isfinite(value) and 0 <= value <= 1 for value in (benign, malignant)) or abs(benign + malignant - 1) > 1e-5:
            raise ValueError(f"Invalid probability in {output}")
        prediction, target = int(row["prediction"]), int(row["target"])
        if prediction != int(malignant > benign):
            raise ValueError(f"Prediction is not the fixed argmax decision in {output}")
        matrix[target][prediction] += 1
        (positives if target else negatives).append(malignant)
    tn, fp = matrix[0]
    fn, tp = matrix[1]
    auc = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives) / (len(positives) * len(negatives))
    benign_f1 = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else 0.0
    malignant_f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    metrics = {"auc": auc, "accuracy": (tn + tp) / len(rows), "macro_f1": (benign_f1 + malignant_f1) / 2,
               "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp)}
    metrics["balanced_accuracy"] = (metrics["sensitivity"] + metrics["specificity"]) / 2
    if any(abs(summary["best_validation"][key] - value) > 1e-8 for key, value in metrics.items()):
        raise ValueError(f"Saved metrics disagree with independently recomputed predictions: {output}")
    if summary["best_validation"]["confusion_matrix"] != matrix:
        raise ValueError(f"Confusion matrix mismatch: {output}")
    return metrics


def aggregate(jobs, runtime):
    individual, grouped = [], {}
    for job in jobs:
        summary = checked_summary(job)
        if not summary or summary["status"] != "completed":
            continue
        metrics = verify_predictions(job, summary)
        individual.append({"dataset": job["dataset"], "backbone": job["backbone"], "seed": job["seed"],
                           "best_epoch": summary["best_epoch"], "completed_epochs": summary["completed_epochs"],
                           **metrics, "output": job["output"]})
        grouped.setdefault((job["dataset"], job["backbone"]), []).append(metrics)
    rows = []
    for (dataset, backbone), results in grouped.items():
        expected_count = sum(job["dataset"] == dataset and job["backbone"] == backbone for job in jobs)
        row = {"dataset": dataset, "backbone": backbone, "completed_seeds": len(results),
               "planned_seeds": expected_count, "complete": len(results) == expected_count}
        for metric in METRICS:
            values = [result[metric] for result in results]
            row[metric + "_mean"] = statistics.mean(values)
            row[metric + "_std"] = statistics.stdev(values) if len(values) > 1 else None
        rows.append(row)
    rows.sort(key=lambda row: (row["dataset"], not row["complete"], -row["auc_mean"]))
    report = {"updated_utc": utc_now(), "completed_runs": len(individual), "planned_runs": len(jobs),
              "metrics_independently_verified": True, "groups": rows, "runs": individual}
    write_json(runtime / "results.json", report)
    write_csv(runtime / "results.csv", rows)
    write_csv(runtime / "runs.csv", individual)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=HERE.parent)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--weights-manifest", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backbones", nargs="+", choices=BACKBONES, default=list(BACKBONES))
    parser.add_argument("--datasets", nargs="+", choices=tuple(OFFICIAL_FINGERPRINTS), default=list(OFFICIAL_FINGERPRINTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--code-commit", default="unrecorded")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args(argv)
    for items in (args.backbones, args.datasets, args.seeds):
        if len(items) != len(set(items)):
            parser.error("Backbones, datasets and seeds must not contain duplicates.")
    project = args.project_root.resolve()
    runtime = (args.runtime or project / "breast-ultrasound/artifacts/backbone_v1_seed42_queue").resolve()
    jobs = make_plan(project, args.backbones, args.datasets, args.seeds)
    if args.plan_only:
        print(json.dumps({"planned_runs": len(jobs), "jobs": jobs}, indent=2))
        return 0
    runtime.mkdir(parents=True, exist_ok=True)
    if args.aggregate_only:
        report = aggregate(jobs, runtime)
        print(f"Verified {report['completed_runs']}/{report['planned_runs']} completed runs.")
        return 0
    manifest_path = args.weights_manifest or runtime / "weights.json"
    weights = json.loads(manifest_path.read_text(encoding="utf-8"))
    if weights["status"] not in ("ready", "staging"):
        parser.error("Provide a ready/staging manifest with pinned identities for every planned checkpoint.")
    for name in args.backbones:
        entry = weights["weights"][name]
        if entry["url"] != backbone_spec(name)["url"] or len(entry["sha256"]) != 64:
            parser.error(f"Pretrained checkpoint identity changed: {name}")
    code_hashes = {path.relative_to(HERE).as_posix(): file_sha256(path)
                   for path in sorted(HERE.glob("*.py")) + sorted((HERE / "configs").glob("*.json"))}
    plan = {"protocol": "backbone_v1", "jobs": jobs, "device": args.device,
            "code_commit": args.code_commit, "code_files": code_hashes,
            "weights_sha256": {name: weights["weights"][name]["sha256"] for name in args.backbones}}
    plan["identity"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    with queue_lock(project / "breast-ultrasound/runs/.backbone_v1_queue.lock", runtime / "status.json") as lock:
        plan_path = runtime / "plan.json"
        if plan_path.exists():
            previous = json.loads(plan_path.read_text())
            if previous["identity"] != plan["identity"]:
                if not compatible_training_plan(previous, plan):
                    raise ValueError("Training code, weights or planned experiments changed; use a separate runtime for a new study.")
                history_path = runtime / "plan_history" / (previous["identity"] + ".json")
                if history_path.exists() and json.loads(history_path.read_text()) != previous:
                    raise ValueError("A different archived plan already exists.")
                write_json(history_path, previous)
                plan["previous_plan_identity"] = previous["identity"]
                for path in (runtime / "preflights").glob("*.json"):
                    report = json.loads(path.read_text())
                    if report.get("status") == "passed" and report.get("plan_identity") == previous["identity"]:
                        report.setdefault("plan_identity_history", []).append(previous["identity"])
                        report["plan_identity"] = plan["identity"]
                        write_json(path, report)
            elif previous.get("previous_plan_identity"):
                plan["previous_plan_identity"] = previous["previous_plan_identity"]
        write_json(plan_path, plan)
        status = {"status": "running", "pid": os.getpid(), "started_utc": utc_now(),
                  "plan_identity": plan["identity"], "planned_runs": len(jobs), "completed_runs": 0,
                  "current": None, "jobs": []}
        env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                   TORCH_HOME=str(project / "breast-ultrasound/artifacts/torch"))
        options = {"pass_fds": (lock.fileno(),)} if sys.platform != "win32" else {}
        verified_models = set()
        for job in jobs:
            summary = checked_summary(job)
            if summary and summary["status"] == "completed":
                verify_predictions(job, summary)
                status["jobs"].append({**job, "status": "completed", "reused": True})
                status["completed_runs"] += 1
                continue
            if job["backbone"] not in verified_models:
                entry = weights["weights"][job["backbone"]]
                deadline = time.monotonic() + 7200
                while not Path(entry["path"]).is_file():
                    status.update(current={**job, "phase": "waiting_for_weights"}, updated_utc=utc_now())
                    write_json(runtime / "status.json", status)
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Official checkpoint did not become ready: {entry['path']}")
                    print(f"WAIT official weights: {job['backbone']}", flush=True)
                    time.sleep(15)
                if file_sha256(entry["path"]) != entry["sha256"]:
                    raise ValueError(f"Cached checkpoint differs from its pinned identity: {job['backbone']}")
                report_path = runtime / "preflights" / (job["backbone"] + ".json")
                previous = json.loads(report_path.read_text()) if report_path.exists() else {}
                if previous.get("plan_identity") != plan["identity"] or previous.get("status") != "passed":
                    preflight_command = [sys.executable, "-u", str(HERE / "preflight_backbones.py"),
                                         "--project-root", str(project), "--runtime", str(runtime),
                                         "--weights-manifest", str(manifest_path), "--report", str(report_path),
                                         "--device", args.device, "--backbones", job["backbone"]]
                    preflight_log = runtime / "logs" / ("preflight_" + job["backbone"] + ".log")
                    preflight_log.parent.mkdir(parents=True, exist_ok=True)
                    current = {**job, "phase": "preflight", "command": preflight_command,
                               "log": str(preflight_log), "started_utc": utc_now()}
                    status.update(current=current, updated_utc=utc_now())
                    with preflight_log.open("a", encoding="utf-8") as log:
                        child = subprocess.Popen(preflight_command, cwd=str(project), env=env,
                                                 stdout=log, stderr=subprocess.STDOUT, **options)
                        current["pid"] = child.pid
                        write_json(runtime / "status.json", status)
                        if child.wait():
                            raise RuntimeError(f"One-batch check failed: {job['backbone']}; see {preflight_log}")
                    checked = json.loads(report_path.read_text())
                    if checked.get("status") != "passed":
                        raise ValueError(f"Preflight did not pass: {job['backbone']}")
                    checked["plan_identity"] = plan["identity"]
                    write_json(report_path, checked)
                verified_models.add(job["backbone"])
                reports = [json.loads(path.read_text()) for path in sorted((runtime / "preflights").glob("*.json"))]
                reports = [report for report in reports if report.get("plan_identity") == plan["identity"]]
                checks = [check for report in reports for check in report["checks"]]
                write_json(runtime / "preflight.json", {"status": "passed" if len(checks) == len(args.backbones) else "partial",
                           "checks": checks, "data_fingerprints": OFFICIAL_FINGERPRINTS, "plan_identity": plan["identity"]})
            command = [sys.executable, "-u", str(HERE / "train.py"), "--dataset", job["dataset"],
                       "--backbone", job["backbone"], "--protocol", "backbone_v1", "--seed", str(job["seed"]),
                       "--data-root", job["data_root"], "--output", job["output"], "--device", args.device,
                       "--weights-path", weights["weights"][job["backbone"]]["path"]]
            if (Path(job["output"]) / "last.pt").exists():
                command.append("--resume")
            log_path = runtime / "logs" / (job["id"] + ".log")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            current = {**job, "phase": "training", "status": "running", "started_utc": utc_now(), "command": command, "log": str(log_path)}
            status.update(current=current, updated_utc=utc_now())
            write_json(runtime / "status.json", status)
            print(f"START {status['completed_runs'] + 1}/{len(jobs)} {job['id']}", flush=True)
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"\nSTART {utc_now()} {' '.join(command)}\n")
                log.flush()
                # On Linux the child inherits the queue lock: a crashed controller cannot create parallel runs.
                child = subprocess.Popen(command, cwd=str(project), env=env, stdout=log, stderr=subprocess.STDOUT, **options)
                current["pid"] = child.pid
                write_json(runtime / "status.json", status)
                return_code = child.wait()
            current.update(status="completed" if return_code == 0 else "failed", return_code=return_code, finished_utc=utc_now())
            status["jobs"].append(current)
            if return_code:
                status.update(status="failed", updated_utc=utc_now())
                write_json(runtime / "status.json", status)
                aggregate(jobs, runtime)
                print(f"FAILED {job['id']}; queue stopped. See {log_path}", flush=True)
                return return_code
            summary = checked_summary(job)
            if not summary or summary["status"] != "completed":
                raise ValueError(f"Child exited without a completed summary: {job['id']}")
            verify_predictions(job, summary)
            status["completed_runs"] += 1
            status.update(current=None, updated_utc=utc_now())
            write_json(runtime / "status.json", status)
            aggregate(jobs, runtime)
            print(f"DONE {status['completed_runs']}/{len(jobs)} {job['id']}", flush=True)
        status.update(status="completed", current=None, finished_utc=utc_now())
        write_json(runtime / "status.json", status)
        aggregate(jobs, runtime)
        return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"Queue stopped: {error}", file=sys.stderr, flush=True)
        raise
