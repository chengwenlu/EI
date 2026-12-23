"""Regressions for missing dependencies and inference-only environment checks."""

from importlib import metadata
import sys

import pytest

from ahu import environment


def test_missing_packages_are_reported_together(monkeypatch):
    original = environment.importlib.util.find_spec
    monkeypatch.setattr(environment.importlib.util, "find_spec", lambda name: None if name in {"numpy", "skimage"} else original(name))
    with pytest.raises(RuntimeError) as error:
        environment.require_dependencies("data")
    message = str(error.value)
    assert "numpy" in message
    assert "scikit-image (import skimage)" in message
    assert "python -m pip install -r requirements-server.txt" in message


def test_analysis_fails_with_install_hint_before_creating_output(tmp_path, monkeypatch, capsys):
    import analyze_redundancy

    original = environment.importlib.util.find_spec
    monkeypatch.setattr(environment.importlib.util, "find_spec", lambda name: None if name == "skimage" else original(name))
    output = tmp_path / "report"
    monkeypatch.setattr(sys, "argv", ["analyze_redundancy.py", "data", "--output", str(output)])
    with pytest.raises(SystemExit) as error:
        analyze_redundancy.main()
    assert error.value.code == 2
    assert "scikit-image (import skimage)" in capsys.readouterr().err
    assert not output.exists()


def test_training_dependency_check_and_version_logging_allow_absent_skimage(monkeypatch):
    original_spec = environment.importlib.util.find_spec
    original_version = environment.metadata.version
    monkeypatch.setattr(environment.importlib.util, "find_spec", lambda name: None if name == "skimage" else original_spec(name))

    def without_skimage(name):
        if name == "scikit-image":
            raise metadata.PackageNotFoundError(name)
        return original_version(name)

    monkeypatch.setattr(environment.metadata, "version", without_skimage)
    environment.require_dependencies("train")
    assert environment.package_version("scikit-image") is None
    assert environment.package_version("torch") is not None


def test_environment_report_collects_import_failures(monkeypatch):
    original = environment.importlib.import_module

    def without_skimage(name):
        if name == "skimage":
            raise ModuleNotFoundError("No module named 'skimage'")
        return original(name)

    monkeypatch.setattr(environment.importlib, "import_module", without_skimage)
    report = environment.inspect_environment("data")
    assert not report["ok"]
    checks = {item["name"]: item for item in report["checks"]}
    assert not checks["scikit-image"]["ok"]
    assert checks["numpy"]["ok"]
    assert checks["matplotlib"]["ok"]


def test_environment_smoke_exercises_apis_without_optimizer_steps(monkeypatch):
    import torch

    def forbidden(*args, **kwargs):
        raise AssertionError("Environment checks must not update model parameters.")

    monkeypatch.setattr(torch.optim.AdamW, "step", forbidden)
    report = environment.inspect_environment("all", smoke=True, device="cpu")
    assert report["ok"], [item for item in report["checks"] if not item["ok"]]
    assert any(item["name"] == "SSIM analysis" for item in report["checks"])
    assert any(item["name"] == "Model inference" for item in report["checks"])
