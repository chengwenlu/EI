import copy
import random

import pytest

from ahu.common import write_json
from ahu.metadata import frame_path, load_manifest, make_manifest, natural_key, parse_folder, read_noise_keys, sample_indices


def test_official_first_label_and_class_indices():
    assert parse_folder("1016_Inflammation,Injury") == ("1016", ["Inflammation", "Injury"])
    with pytest.raises(ValueError):
        parse_folder("1_Unknown")
    assert parse_folder("1061_Tumor,Tumor") == ("1061", ["Tumor", "Tumor"])


def test_noise_corruption_sorting_and_empty_samples(tiny_manifest):
    manifest = tiny_manifest
    audit = manifest["audit"]
    assert audit["usable_samples"] == 19
    assert audit["usable_frames"] == 57
    assert audit["noise_frames_excluded"] == 3
    assert len(audit["corrupt_frames_excluded"]) == 1
    assert audit["excluded_samples"][0]["folder"] == "4_Stone"
    assert manifest["samples"][0]["target"] == 0
    assert [path.split("/")[-1] for path in manifest["samples"][0]["frames"]] == ["01.jpg", "02.jpg", "10.jpg"]
    assert sorted(["01", "100", "11", "2"], key=natural_key) == ["01", "2", "11", "100"]


def test_repeated_source_labels_are_preserved_and_audited(tiny_data):
    from PIL import Image

    folder = tiny_data / "1061_Tumor,Tumor"
    folder.mkdir()
    Image.new("RGB", (16, 16)).save(folder / "01.jpg")
    manifest = make_manifest(tiny_data)
    repeated = manifest["audit"]["repeated_label_samples"]
    assert repeated == [{"sample_id": "1061", "folder": "1061_Tumor,Tumor", "labels": ["Tumor", "Tumor"]}]
    record = next(r for r in manifest["samples"] if r["sample_id"] == "1061")
    assert record["target"] == 0


def test_split_matches_sklearn_80_20(tiny_data, tiny_manifest):
    from sklearn.model_selection import train_test_split

    ids = [r["sample_id"] for r in tiny_manifest["samples"]]
    expected_train, expected_val = train_test_split(ids, test_size=0.2, random_state=42)
    assert tiny_manifest["splits"] == {"train": expected_train, "val": expected_val}
    assert not set(expected_train) & set(expected_val)
    assert len(expected_val) == 4
    assert make_manifest(tiny_data)["fingerprint"] == tiny_manifest["fingerprint"]


def test_manifest_roundtrip_and_tampering(tiny_manifest, tmp_path):
    path = tmp_path / "manifest.json"
    write_json(path, tiny_manifest)
    assert load_manifest(path)["fingerprint"] == tiny_manifest["fingerprint"]
    changed = copy.deepcopy(tiny_manifest)
    changed["splits"]["val"][0] = changed["splits"]["train"][0]
    write_json(path, changed)
    with pytest.raises(ValueError, match="fingerprint"):
        load_manifest(path)


def test_portable_noise_and_safe_relative_paths(tmp_path):
    path = tmp_path / "noise.txt"
    path.write_text("C:\\old\\1_Tumor\\01.jpg\n/old/1_Tumor/01.jpg\n", encoding="utf-8")
    assert read_noise_keys(path) == {"1_Tumor/01.jpg"}
    assert frame_path(tmp_path, "1_Tumor/01.jpg") == tmp_path / "1_Tumor" / "01.jpg"
    for invalid in ("../01.jpg", "/absolute.jpg", "C:/file.jpg", "folder\\01.jpg"):
        with pytest.raises(ValueError):
            frame_path(tmp_path, invalid)


@pytest.mark.parametrize("length", [1, 2, 7, 8, 9, 71, 801])
def test_frame_selection_never_invents_repetition(length):
    for training in (False, True):
        result = sample_indices(length, 8, training, random.Random(42))
        assert len(result) == min(length, 8)
        assert result == sorted(set(result))
        assert all(0 <= index < length for index in result)
