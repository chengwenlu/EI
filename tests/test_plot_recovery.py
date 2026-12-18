"""Restore existing analysis plots without reading frames or changing statistics."""

import json
import sys

import pytest

from ahu import redundancy


@pytest.fixture
def saved_report(tmp_path):
    folder = tmp_path / "saved_report"
    folder.mkdir()
    (folder / "summary.json").write_text(json.dumps({"thresholds": [0.93], "num_samples": 2}), encoding="utf-8")
    (folder / "per_sample.csv").write_text(
        "sample_id,sequence_ssim_0.93_coverage,model_input_ssim_0.93_coverage\n1,0.5,1\n2,,\n", encoding="utf-8")
    (folder / "example_pairs.json").write_text("[]\n", encoding="utf-8")
    return folder


def test_restore_uses_saved_thresholds_preserves_singletons_and_statistics(saved_report, monkeypatch):
    original_files = {path.name: path.read_bytes() for path in saved_report.iterdir()}
    original_plot = redundancy.plot_distributions
    captured = {}

    def record_plot(rows, thresholds, output):
        captured.update(rows=rows, thresholds=thresholds)
        return original_plot(rows, thresholds, output)

    def forbidden(*args, **kwargs):
        raise AssertionError("Plot recovery must use saved statistics exclusively.")

    monkeypatch.setattr(redundancy, "similarity_matrix", forbidden)
    monkeypatch.setattr(redundancy.Image, "open", forbidden)
    monkeypatch.setattr(redundancy, "plot_distributions", record_plot)
    path = redundancy.restore_distribution_plot(saved_report)
    assert path.read_bytes().startswith(b"\x89PNG")
    assert captured["thresholds"] == [0.93]
    assert captured["rows"][0]["sequence_ssim_0.93_coverage"] == 0.5
    assert captured["rows"][1]["sequence_ssim_0.93_coverage"] is None
    assert {name: (saved_report / name).read_bytes() for name in original_files} == original_files
    assert not list(saved_report.glob(".similarity_distributions-*.tmp"))


def test_plot_cli_reuses_existing_report_directory(saved_report, monkeypatch, capsys):
    import analyze_redundancy

    monkeypatch.setattr(sys, "argv", ["analyze_redundancy.py", "plot", "--input", str(saved_report)])
    analyze_redundancy.main()
    assert (saved_report / "similarity_distributions.png").is_file()
    assert "Distribution plot saved" in capsys.readouterr().out


@pytest.mark.parametrize("filename, content, message", [
    ("summary.json", None, "summary.json"),
    ("per_sample.csv", None, "per_sample.csv"),
    ("summary.json", "{broken", "summary.json"),
    ("summary.json", "[]", "JSON object"),
    ("summary.json", '{"thresholds": [], "num_samples": 2}', "thresholds"),
    ("summary.json", '{"thresholds": [NaN], "num_samples": 2}', "finite numbers"),
    ("per_sample.csv", "sample_id,other_column\n1,0.5\n", "Missing coverage columns"),
    ("per_sample.csv", "sequence_ssim_0.93_coverage,model_input_ssim_0.93_coverage\nNaN,1\n2,\n", "Invalid coverage"),
    ("per_sample.csv", "sequence_ssim_0.93_coverage,model_input_ssim_0.93_coverage\n1.5,1\n", "Invalid coverage"),
    ("per_sample.csv", "sequence_ssim_0.93_coverage,model_input_ssim_0.93_coverage\n0.5,1\n", "Expected 2 samples"),
    ("per_sample.csv", "sequence_ssim_0.93_coverage,model_input_ssim_0.93_coverage\n0.5,1,extra\n", "Too many values"),
    ("per_sample.csv", "sequence_ssim_0.93_coverage,model_input_ssim_0.93_coverage,sequence_ssim_0.93_coverage\n0.5,1,0.5\n", "Duplicate CSV column names"),
])
def test_restore_reports_missing_or_corrupt_inputs(saved_report, filename, content, message):
    path = saved_report / filename
    if content is None:
        path.unlink()
    else:
        path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        redundancy.restore_distribution_plot(saved_report)
    assert not (saved_report / "similarity_distributions.png").exists()


def test_plot_cli_input_error_is_actionable(saved_report, monkeypatch, capsys):
    import analyze_redundancy

    (saved_report / "per_sample.csv").unlink()
    monkeypatch.setattr(sys, "argv", ["analyze_redundancy.py", "plot", "--input", str(saved_report)])
    with pytest.raises(SystemExit) as error:
        analyze_redundancy.main()
    assert error.value.code == 2
    assert "per_sample.csv" in capsys.readouterr().err


def test_render_failure_preserves_existing_plot_and_closes_figure(saved_report, monkeypatch):
    from matplotlib.figure import Figure
    from ahu.common import plotting_pyplot

    path = saved_report / "similarity_distributions.png"
    path.write_bytes(b"existing plot")
    plt = plotting_pyplot()
    existing_figures = plt.get_fignums()

    def fail_render(*args, **kwargs):
        raise OSError("synthetic rendering failure")

    monkeypatch.setattr(Figure, "savefig", fail_render)
    with pytest.raises(OSError, match="synthetic rendering failure"):
        redundancy.restore_distribution_plot(saved_report)
    assert path.read_bytes() == b"existing plot"
    assert not list(saved_report.glob(".similarity_distributions-*.tmp"))
    assert plt.get_fignums() == existing_figures
