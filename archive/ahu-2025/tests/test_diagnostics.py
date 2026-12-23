import csv
import importlib
import json

import numpy as np
import pytest

from ahu.metrics import classification_metrics
from ahu.redundancy import analyze_data, similarity_matrix, similarity_statistics


def test_similarity_excludes_diagonal_and_singletons():
    identical = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)
    matrix = similarity_matrix([identical, identical.copy()])
    assert matrix[0, 1] == pytest.approx(1)
    stats = similarity_statistics(matrix, 0.98)
    assert stats == {"pair_fraction": 1.0, "frame_coverage": 1.0, "pairs": 1, "similar_pairs": 1}
    assert similarity_statistics(np.eye(1), 0.9)["frame_coverage"] is None
    assert similarity_statistics(np.eye(3), 0.9)["frame_coverage"] == 0


def test_topk_and_missing_class_reporting():
    logits = np.tile(np.arange(13, dtype=float), (3, 1))
    metrics = classification_metrics([12, 11, 8], logits)
    assert metrics["top1"] == pytest.approx(1 / 3)
    assert metrics["top3"] == pytest.approx(2 / 3)
    assert metrics["top5"] == 1
    assert len(metrics["missing_classes"]) == 10
    assert len(metrics["confusion_matrix"]) == 13
    assert np.isfinite(metrics["macro_f1"])


def test_small_real_file_analysis(tiny_manifest, tiny_data, tmp_path):
    output = tmp_path / "report"
    output.mkdir()
    summary = analyze_data(tiny_manifest, tiny_data, output, max_frames=3, limit_samples=2)
    assert summary["num_samples"] == 2
    assert summary["total_exact_duplicate_frames_within_samples"] == 2
    assert summary["model_input_frame_count"] == 8
    assert (output / "similar_pairs.jpg").is_file()
    assert (output / "similarity_distributions.png").is_file()
    saved = json.loads((output / "summary.json").read_text())
    assert saved["manifest_fingerprint"] == tiny_manifest["fingerprint"]
    with (output / "per_sample.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["model_input_frames_examined"] == "3"


def test_entrypoint_imports_do_not_start_experiments(monkeypatch):
    import ahu.engine
    import ahu.redundancy
    import ahu.robustness

    def forbidden(*args, **kwargs):
        raise AssertionError("An entrypoint started an experiment during import.")

    monkeypatch.setattr(ahu.engine, "run_training", forbidden)
    monkeypatch.setattr(ahu.engine, "run_evaluation", forbidden)
    monkeypatch.setattr(ahu.redundancy, "analyze_data", forbidden)
    monkeypatch.setattr(ahu.robustness, "analyze_predictions", forbidden)
    for module in ("train", "evaluate", "prepare_data", "analyze_redundancy", "check_environment"):
        importlib.import_module(module)
