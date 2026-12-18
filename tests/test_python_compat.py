"""Regression checks for CLI and path APIs unavailable in Python 3.8."""

import argparse
import json
from pathlib import Path
import sys

import pytest

from ahu.metadata import frame_path


@pytest.mark.parametrize(
    "flags, expected",
    [([], True), (["--verify-images"], True), (["--no-verify-images"], False)],
)
def test_prepare_flags_without_boolean_optional_action(tiny_data, tmp_path, monkeypatch, flags, expected):
    import prepare_data

    monkeypatch.delattr(argparse, "BooleanOptionalAction", raising=False)
    output = tmp_path / "manifest.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["prepare_data.py", "--data-root", str(tiny_data), "--output", str(output), *flags],
    )
    prepare_data.main()
    manifest = json.loads(output.read_text(encoding="utf-8"))
    assert manifest["audit"]["image_contents_verified"] is expected


@pytest.mark.parametrize(
    "flags, expected",
    [([], True), (["--pretrained"], True), (["--no-pretrained"], False)],
)
def test_train_flags_without_boolean_optional_action(monkeypatch, flags, expected):
    import ahu.engine
    import train

    monkeypatch.delattr(argparse, "BooleanOptionalAction", raising=False)
    captured = {}

    def capture_config(config, resume):
        captured.update(config=config)

    monkeypatch.setattr(ahu.engine, "run_training", capture_config)
    monkeypatch.setattr(sys, "argv", ["train.py", *flags])
    train.main()
    assert captured["config"]["model"]["pretrained"] is expected


def test_frame_paths_without_is_relative_to(tmp_path):
    class LegacyPath:
        """Expose the pathlib methods used here that existed in Python 3.8."""

        def __init__(self, value):
            self.path = Path(value)

        def resolve(self):
            return LegacyPath(self.path.resolve())

        def joinpath(self, *parts):
            return LegacyPath(self.path.joinpath(*parts))

        def relative_to(self, other):
            return self.path.relative_to(other.path)

    root = LegacyPath(tmp_path)
    assert frame_path(root, "1_Tumor/01.jpg").path == tmp_path / "1_Tumor" / "01.jpg"
    with pytest.raises(ValueError):
        frame_path(root, "../outside.jpg")
