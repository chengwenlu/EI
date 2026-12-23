"""Lightweight startup logging and numerical-library initialization."""

from contextlib import contextmanager
import importlib
import importlib.util
import sys
import time


@contextmanager
def stage(message: str):
    """Print before potentially slow work and flush both status messages."""
    started = time.monotonic()
    print(f"[START] {message}", flush=True)
    try:
        yield
    except BaseException:
        print(f"[FAIL] {message} ({time.monotonic() - started:.2f}s)", flush=True)
        raise
    else:
        print(f"[OK] {message} ({time.monotonic() - started:.2f}s)", flush=True)


def preload_optional_torch():
    """Initialize installed PyTorch before NumPy for the server mvi environment."""
    if "torch" in sys.modules:
        return "PyTorch already loaded"
    if importlib.util.find_spec("torch") is None:
        return "PyTorch absent, using CPU analysis dependencies"
    with stage("Importing optional PyTorch before numerical libraries"):
        importlib.import_module("torch")
    return "PyTorch loaded before numerical libraries"
