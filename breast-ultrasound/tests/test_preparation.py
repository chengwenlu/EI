from collections import Counter
import io
import json
from unittest.mock import patch
import zipfile

import pytest

import prepare_and_train as prepare
from test_dataset import make_whbus


def test_segmented_resume_keeps_only_a_contiguous_verified_prefix(tmp_path, monkeypatch):
    content = b"PK\x03\x04" + bytes(range(120))
    spec = {"name": "buvimgs.zip", "size": len(content), "url": "https://example.test/archive", "magic": b"PK\x03\x04"}
    (tmp_path / "buvimgs.zip.part").write_bytes(content[:8])
    calls = Counter()

    def fetch(spec, start, end):
        calls[start] += 1
        if start == 8 and calls[start] == 1:
            raise EOFError("Connection ended inside a range")
        return content[start:end + 1]

    monkeypatch.setattr(prepare, "fetch_range", fetch)
    monkeypatch.setattr(prepare.time, "sleep", lambda seconds: None)
    prepare.download_file(tmp_path, "WHBUS", spec, workers=2, chunk_size=16)
    assert (tmp_path / "buvimgs.zip").read_bytes() == content
    assert calls[8] == 2
    assert not (tmp_path / "buvimgs.zip.part").exists()


def test_short_range_response_is_rejected():
    response = io.BytesIO(b"short")
    response.status = 206
    response.headers = {"Content-Range": "bytes 0-9/10"}
    with patch.object(prepare, "urlopen", return_value=response):
        with pytest.raises(EOFError, match="Short range"):
            prepare.range_bytes({"name": "archive", "size": 10, "url": "https://example.test"}, 0, 9)


@pytest.mark.parametrize("member", ["../escape", "/absolute", "C:\\outside", "benign/../../escape"])
def test_archive_paths_cannot_escape_the_extraction_directory(member):
    with pytest.raises(ValueError, match="invalid output path"):
        prepare.check_member(member)


def test_completed_archive_is_extracted_and_accepted_by_the_real_dataset(tmp_path, monkeypatch):
    source = make_whbus(tmp_path / "source")
    project = tmp_path / "project"
    root = project / "dataset" / "WHBUS"
    root.mkdir(parents=True)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in source.rglob("*.png"):
            archive.writestr(path.relative_to(source).as_posix(), path.read_bytes())
    files = {"buvimgs.zip": buffer.getvalue(),
             **{name: (source / name).read_bytes() for name in ("tsm_train.txt", "tsm_val.txt")}}
    specs = [{"name": name, "size": len(data), "id": name} for name, data in files.items()]
    # verify_saved uses the published spec table; this fixture substitutes its own tiny files.
    monkeypatch.setattr(prepare.whbus, "FILES", tuple(specs))
    monkeypatch.setattr(prepare, "PROJECT", project)
    monkeypatch.setattr(prepare, "range_bytes", lambda spec, start, end: files[spec["name"]][start:end + 1])
    (root / "buvimgs.zip.part").write_bytes(files["buvimgs.zip"][:32])
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    real_load = prepare.load_datasets

    def load_after_extraction(*args, **kwargs):
        saved = json.loads((root / "download_status.json").read_text())
        assert saved["extracted"] is True
        assert json.loads((runtime / "status.json").read_text())["status"] == "checking_dataset"
        return real_load(*args, **kwargs)

    monkeypatch.setattr(prepare, "load_datasets", load_after_extraction)
    validated = prepare.prepare_dataset("whbus", runtime / "status.json", workers=2, chunk_size=1024)
    assert validated["status"] == "ready" and validated["decoded_video_clips"] == 4
    assert validated["verified_frame_files"] == 12
    assert validated["class_counts"] == {"train": {"benign": 1, "malignant": 1}, "val": {"benign": 1, "malignant": 1}}
    assert (root / "buvimgs/benign/benign_train/000000.png").is_file()
    saved = json.loads((root / "download_status.json").read_text())
    assert saved["status"] == "completed" and saved["extracted"] is True
