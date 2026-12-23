"""Small synthetic fixtures. No fixture optimizes a model or downloads weights."""

from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from ahu.constants import CLASSES
from ahu.metadata import make_manifest


@pytest.fixture
def tiny_data(tmp_path):
    root = tmp_path / "Processed Data"
    root.mkdir()
    for number in range(1, 21):
        label = CLASSES[(number - 1) % len(CLASSES)]
        folder = root / f"{number}_{label + ',Stone' if number == 1 else label}"
        folder.mkdir()
        pixels = np.random.default_rng(number).integers(0, 256, (16, 16, 3), dtype=np.uint8)
        for frame in (1, 2, 10):
            values = pixels if frame != 10 else 255 - pixels
            Image.fromarray(values).save(folder / f"{frame:02d}.jpg")
    (root / "3_Inflammation" / "11.jpg").write_bytes(b"not a jpeg")
    (root / "noise_files.txt").write_text("\n".join(f"/old/server/pretreat\\4_Stone\\{frame:02d}.jpg" for frame in (1, 2, 10)), encoding="utf-8")
    (root / "._noise_files.txt").write_bytes(b"metadata")
    return root


@pytest.fixture
def tiny_manifest(tiny_data):
    return make_manifest(tiny_data)
