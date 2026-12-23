"""Dependency checks and inference-only smoke checks for the supported commands."""

from __future__ import annotations

import importlib
import importlib.util
from importlib import metadata
import io
import math
import os
import platform
import subprocess
import sys
import time

from .common import PROJECT_ROOT
from .constants import POOLING_MODES
from .runtime import preload_optional_torch, stage

DEPENDENCIES = {
    "torch": "torch",
    "torchvision": "torchvision",
    "numpy": "numpy",
    "Pillow": "PIL",
    "PyYAML": "yaml",
    "scikit-learn": "sklearn",
    "scikit-image": "skimage",
    "matplotlib": "matplotlib",
    "tqdm": "tqdm",
    "packaging": "packaging",
}
PROFILES = {
    "prepare": ("numpy", "Pillow", "PyYAML", "scikit-learn"),
    "data": ("numpy", "Pillow", "PyYAML", "scikit-image", "matplotlib", "tqdm"),
    "plot": ("numpy", "Pillow", "scikit-image", "matplotlib", "tqdm"),
    "train": ("torch", "torchvision", "numpy", "Pillow", "PyYAML", "scikit-learn", "matplotlib", "tqdm"),
    "evaluate": ("torch", "torchvision", "numpy", "Pillow", "scikit-learn", "matplotlib", "tqdm"),
    "predictions": ("torch", "torchvision", "numpy", "Pillow", "scikit-learn", "matplotlib", "tqdm"),
    "natural": ("torch", "torchvision", "numpy", "Pillow", "scikit-learn", "scikit-image", "matplotlib", "tqdm"),
    "all": tuple(DEPENDENCIES),
}
PROJECT_MODULES = {
    "prepare": ("ahu.metadata", "prepare_data"),
    "data": ("ahu.redundancy", "analyze_redundancy"),
    "plot": ("ahu.redundancy", "analyze_redundancy"),
    "train": ("ahu.dataset", "ahu.models", "ahu.metrics", "ahu.engine", "train"),
    "evaluate": ("ahu.dataset", "ahu.models", "ahu.metrics", "ahu.engine", "evaluate"),
    "predictions": ("ahu.robustness", "analyze_redundancy"),
    "natural": ("ahu.natural", "analyze_redundancy"),
}
STARTUP_ARGUMENTS = {
    "train": ("train.py",),
    "evaluate": ("evaluate.py", "--checkpoint", "unused.pt", "--output", "unused"),
    "data": ("analyze_redundancy.py", "data"),
    "plot": ("analyze_redundancy.py", "plot", "--input", "unused"),
    "predictions": ("analyze_redundancy.py", "predictions", "--checkpoint", "unused.pt"),
    "natural": ("analyze_redundancy.py", "natural", "--checkpoint", "unused.pt"),
}


def package_version(name: str):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def require_dependencies(profile: str):
    """Check all direct imports needed by one command before its heavy imports."""
    if sys.version_info < (3, 8):
        raise RuntimeError("AHU requires Python 3.8 or newer.")
    missing = []
    for package in PROFILES[profile]:
        module = DEPENDENCIES[package]
        if importlib.util.find_spec(module) is None:
            missing.append(f"{package} (import {module})")
    if missing:
        lines = [f"Missing packages for {profile}", *[f"  {item}" for item in missing]]
        lines.append("Install scientific dependencies in the active mvi environment with")
        lines.append("  python -m pip install -r requirements-server.txt")
        if any(item.startswith(("torch ", "torchvision ")) for item in missing):
            lines.append("Also install a matching torch and torchvision build for your CUDA version.")
        lines.append("Check the active interpreter and all dependencies with")
        lines.append("  python check_environment.py")
        raise RuntimeError("\n".join(lines))


def _record_check(checks: list, name: str, operation, on_result=None):
    started = time.monotonic()
    if on_result is not None:
        print(f"[CHECK] {name}", flush=True)
    try:
        detail = operation()
        item = {"name": name, "ok": True, "detail": detail}
    except Exception as exc:
        item = {"name": name, "ok": False, "detail": f"{type(exc).__name__}: {exc}"}
    item["seconds"] = time.monotonic() - started
    checks.append(item)
    if on_result is not None:
        on_result(item)


def _check_startup(profile: str, timeout: float):
    """Exercise the CLI import path before any data or model initialization."""
    arguments = STARTUP_ARGUMENTS[profile]
    command = [sys.executable, "-u", str(PROJECT_ROOT / arguments[0]), *arguments[1:], "--check-startup"]
    child_env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    try:
        result = subprocess.run(command, cwd=str(PROJECT_ROOT), env=child_env, capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Fresh {profile} startup exceeded {timeout:g}s. Last output {exc.stdout!r} {exc.stderr!r}") from exc
    if result.returncode:
        raise RuntimeError(f"Fresh {profile} startup exited with {result.returncode}.\n{result.stdout}\n{result.stderr}")
    return f"Fresh process passed {' '.join(command[2:])}"


def _check_package(package: str, specifications: dict):
    module = importlib.import_module(DEPENDENCIES[package])
    installed = package_version(package) or getattr(module, "__version__", None)
    if installed is None:
        raise RuntimeError("Imported package has no identifiable version.")
    requirement = specifications.get(package.lower().replace("_", "-"))
    if requirement is not None and installed not in requirement.specifier:
        raise RuntimeError(f"Installed {installed} does not satisfy {requirement}.")
    return {"version": str(installed), "module": DEPENDENCIES[package], "path": getattr(module, "__file__", None)}


def _image_smoke():
    import numpy as np
    from PIL import Image

    image = Image.new("RGB", (16, 16), (100, 120, 150)).resize((32, 32), Image.Resampling.BILINEAR)
    values = np.asarray(image)
    if values.shape != (32, 32, 3):
        raise RuntimeError("Unexpected image conversion shape.")
    return "Pillow resampling and NumPy conversion succeeded"


def _ssim_smoke():
    import numpy as np
    from .redundancy import similarity_matrix, similarity_statistics

    image = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)
    matrix = similarity_matrix([image, image.copy()])
    if similarity_statistics(matrix, 0.98)["frame_coverage"] != 1.0:
        raise RuntimeError("Unexpected SSIM result for identical frames.")
    return "SSIM and high-similarity frame statistics succeeded"


def _plot_smoke():
    from .common import plotting_pyplot

    plt = plotting_pyplot()
    figure, axis = plt.subplots()
    try:
        axis.plot([0, 1], [0, 1])
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png")
        if not buffer.getvalue().startswith(b"\x89PNG"):
            raise RuntimeError("PNG rendering failed.")
    finally:
        plt.close(figure)
    return "Headless Matplotlib PNG rendering succeeded"


def _model_smoke(device_name: str):
    import torch
    import numpy as np
    from .engine import autocast_context, create_grad_scaler, resolve_device
    from .metrics import classification_metrics
    from .models import FrameClassifier

    device = resolve_device(device_name)
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.inference_mode():
            with stage(f"Initializing synthetic inputs on {device}"):
                frames = torch.zeros(1, 3, 3, 32, 32, device=device)
                mask = torch.tensor([[True, True, False]], device=device)
            for pooling in POOLING_MODES:
                with stage(f"Checking {pooling} ResNet-18 forward on {device}"):
                    model = FrameClassifier(pretrained=False, pooling=pooling, maxsoft_density="visual_class").to(device).eval()
                    with autocast_context(device, device.type == "cuda"):
                        result = model(frames, mask)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                logits = result["logits"].float().cpu().numpy()
                if logits.shape != (1, 13) or not np.isfinite(logits).all():
                    raise RuntimeError(f"Unexpected {pooling} predictions.")
                classification_metrics([0], logits)
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
                torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
                create_grad_scaler(device.type == "cuda")
            buffer = io.BytesIO()
            torch.save({"tensor": torch.tensor([1.0])}, buffer)
            buffer.seek(0)
            torch.load(buffer, map_location="cpu", weights_only=True)
    finally:
        torch.set_num_threads(original_threads)
    return f"ResNet-18 pooling modes, metrics, checkpoint loading and optimizer initialization succeeded on {device}"


def inspect_environment(profile: str = "all", smoke: bool = False, device: str = "auto", on_result=None, startup_timeout: float = 90.0) -> dict:
    if not math.isfinite(startup_timeout) or startup_timeout <= 0:
        raise ValueError("startup_timeout must be finite and positive.")
    report = {
        "executable": sys.executable,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "profile": profile,
        "checks": [],
    }
    checks = report["checks"]
    python_check = {"name": "Python", "ok": sys.version_info >= (3, 8), "detail": "Python >=3.8 is required", "seconds": 0.0}
    checks.append(python_check)
    if on_result is not None:
        on_result(python_check)
    startup_profiles = tuple(STARTUP_ARGUMENTS) if profile == "all" else (profile,)
    for startup_profile in startup_profiles:
        if startup_profile in STARTUP_ARGUMENTS:
            _record_check(checks, f"Fresh startup {startup_profile}",
                          lambda name=startup_profile: _check_startup(name, startup_timeout), on_result)
    if profile in ("data", "plot"):
        _record_check(checks, "Optional PyTorch preload", preload_optional_torch, on_result)
        if not checks[-1]["ok"]:
            report["ok"] = False
            return report
    specifications = {}
    try:
        from packaging.requirements import Requirement

        for line in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                requirement = Requirement(line)
                specifications[requirement.name.lower().replace("_", "-")] = requirement
    except Exception as exc:
        item = {"name": "Dependency specifications", "ok": False, "detail": f"{type(exc).__name__}: {exc}", "seconds": 0.0}
        checks.append(item)
        if on_result is not None:
            on_result(item)
    for package in PROFILES[profile]:
        _record_check(checks, package, lambda package=package: _check_package(package, specifications), on_result)
    dependencies_ok = all(item["ok"] for item in checks)
    if dependencies_ok:
        if profile == "all":
            modules = tuple(dict.fromkeys(
                module
                for profile_modules in PROJECT_MODULES.values()
                for module in profile_modules
            ))
        else:
            modules = PROJECT_MODULES[profile]
        for module in modules:
            _record_check(checks, module, lambda module=module: str(importlib.import_module(module).__file__), on_result)
        if smoke and all(item["ok"] for item in checks):
            _record_check(checks, "Image operations", _image_smoke, on_result)
            if "matplotlib" in PROFILES[profile]:
                _record_check(checks, "Plot rendering", _plot_smoke, on_result)
            if "scikit-image" in PROFILES[profile]:
                _record_check(checks, "SSIM analysis", _ssim_smoke, on_result)
            if "torch" in PROFILES[profile]:
                _record_check(checks, "Model inference", lambda: _model_smoke(device), on_result)
    report["ok"] = all(item["ok"] for item in checks)
    return report
