"""Fresh-process startup checks and immediately flushed diagnostics."""

import io
import os
import subprocess
import sys
import textwrap

import pytest

from ahu.common import PROJECT_ROOT
from ahu.environment import STARTUP_ARGUMENTS, _check_startup, _record_check
from ahu.runtime import stage


def run_startup(profile, guard):
    arguments = STARTUP_ARGUMENTS[profile]
    argv = [str(PROJECT_ROOT / arguments[0]), *arguments[1:], "--check-startup"]
    script = textwrap.dedent(guard) + f"\nsys.argv = {argv!r}\nrunpy.run_path(sys.argv[0], run_name='__main__')\n"
    return subprocess.run([sys.executable, "-u", "-c", script], cwd=str(PROJECT_ROOT),
                          env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)


@pytest.mark.parametrize("profile", tuple(STARTUP_ARGUMENTS))
def test_real_entrypoint_loads_torch_before_numpy_in_fresh_process(profile):
    result = run_startup(profile, """
        import builtins
        import runpy
        import sys

        assert 'numpy' not in sys.modules
        assert 'torch' not in sys.modules
        original_import = builtins.__import__

        def ordered_import(name, *args, **kwargs):
            if name.split('.')[0] == 'numpy' and 'torch' not in sys.modules:
                raise AssertionError('NumPy loaded before PyTorch')
            return original_import(name, *args, **kwargs)

        builtins.__import__ = ordered_import
    """)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "[START] Importing" in result.stdout
    assert "[OK] Importing" in result.stdout


@pytest.mark.parametrize("profile", ("data", "plot"))
def test_analysis_startup_supports_environment_without_torch(profile):
    result = run_startup(profile, """
        import builtins
        import importlib.util
        import runpy
        import sys

        original_spec = importlib.util.find_spec
        original_import = builtins.__import__
        importlib.util.find_spec = lambda name, *args: None if name == 'torch' else original_spec(name, *args)

        def without_torch(name, *args, **kwargs):
            if name.split('.')[0] == 'torch':
                raise AssertionError('CPU analysis tried to import absent PyTorch')
            return original_import(name, *args, **kwargs)

        builtins.__import__ = without_torch
    """)
    assert result.returncode == 0, result.stdout + result.stderr


def test_stage_flushes_before_and_after_work(monkeypatch):
    class Output(io.StringIO):
        flushes = 0

        def flush(self):
            self.flushes += 1
            super().flush()

    output = Output()
    monkeypatch.setattr(sys, "stdout", output)
    with stage("Synthetic operation"):
        assert output.getvalue() == "[START] Synthetic operation\n"
        assert output.flushes == 1
    assert "[OK] Synthetic operation (" in output.getvalue()
    assert output.getvalue().endswith("s)\n")
    assert output.flushes == 2
    with pytest.raises(ValueError):
        with stage("Failed operation"):
            raise ValueError("synthetic failure")
    assert "[FAIL] Failed operation (" in output.getvalue()
    assert output.flushes == 4


def test_checks_emit_each_result_before_next_operation(capsys):
    completed = []
    checks = []

    def first_operation():
        assert "[CHECK] First" in capsys.readouterr().out
        return "first result"

    _record_check(checks, "First", first_operation, completed.append)
    assert completed == checks
    assert completed[0]["seconds"] >= 0
    _record_check(checks, "Second", lambda: completed[0]["detail"], completed.append)
    assert len(completed) == 2


def test_startup_probe_uses_same_interpreter_and_handles_timeout(monkeypatch):
    def timeout(command, **kwargs):
        assert command[:2] == [sys.executable, "-u"]
        assert command[-1] == "--check-startup"
        assert command[2] == str(PROJECT_ROOT / "train.py")
        assert kwargs["timeout"] == 0.01
        raise subprocess.TimeoutExpired(command, 0.01, output=b"last stage")

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(RuntimeError, match="last stage"):
        _check_startup("train", 0.01)
