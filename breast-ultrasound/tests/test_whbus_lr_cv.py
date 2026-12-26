from contextlib import nullcontext
from types import SimpleNamespace

import run_whbus_lr_cv as study
from run_whbus_input_cv import training_args
from train import parse_args


def test_rate_plan_reuses_exact_reference_and_varies_peak_rates(tmp_path):
    jobs = study.make_jobs(tmp_path)
    assert len(jobs) == len({job["output"] for job in jobs}) == 9
    assert len([job for job in jobs if not job["reused"]]) == 6
    for job in jobs:
        args = training_args(tmp_path, job, tmp_path / "folds.json", tmp_path / "tsm.pth")
        _, _, config = parse_args(args + ["--device", "cpu"])
        assert (config["num_frames"], config["image_size"], config["batch_size"]) == (32, 224, 4)
        assert config["fold"] == job["fold"] and config["seed"] == 42
        assert config["learning_rate"] == job["learning_rate"] and config["backbone_lr_multiplier"] == 0.1
        assert config["selection_metric"] == "accuracy"
        if job["reused"]:
            assert config["protocol"] == "whbus_input_v1" and config["learning_rate"] == 1e-4
        else:
            assert config["protocol"] == "whbus_lr_v1" and config["learning_rate"] in (5e-5, 3e-4)


def test_queue_waits_for_busy_devices_then_launches_only_pending_folds(tmp_path, monkeypatch):
    low, reference = study.make_jobs(tmp_path)[:2]
    reports = iter([{reference["id"]: {"reused": True}},
                    {reference["id"]: {"reused": True}, low["id"]: {"reused": False}}])
    availability = iter([{}, {2: "GPU-id"}])
    states, launched = [], []

    def launch(command, **kwargs):
        launched.append(command)
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-id"
        return SimpleNamespace(pid=111, poll=lambda: 0)

    lock = SimpleNamespace(fileno=lambda: 123)
    monkeypatch.setattr(study, "report", lambda jobs, runtime: next(reports))
    monkeypatch.setattr(study, "idle_gpu_uuids", lambda indices, **kwargs: next(availability))
    monkeypatch.setattr(study, "device_lock", lambda root, device: nullcontext(lock))
    monkeypatch.setattr(study.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(study.subprocess, "Popen", launch)
    monkeypatch.setattr(study, "write_json", lambda path, state: states.append(state["status"]))
    status = {"status": "preparing", "current": {}}
    study.train_on_idle_gpus(tmp_path, [low, reference], tmp_path, tmp_path / "folds.json", tmp_path / "tsm.pth",
                            [2, 3], 2, lock, status)
    assert states == ["waiting_for_gpu", "running", "completed"]
    assert len(launched) == status["completed_runs"] == status["reused_runs"] == 1
    assert launched[0][launched[0].index("--output") + 1] == low["output"]
