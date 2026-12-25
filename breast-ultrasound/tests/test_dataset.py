import json
from pathlib import Path

from PIL import Image
import pytest
import torch

from dataset import KINETICS_MEAN, KINETICS_STD, load_datasets, miccai_root, relative_source_path, sample_indices


def make_frames(root, relative, count):
    directory = root / relative
    directory.mkdir(parents=True)
    for index in range(count):
        image = Image.new("L", (12, 10), 30 + index * 20)
        image.save(directory / f"{index:06d}.png")


def make_whbus(root, nested=False):
    frame_root = root / "buvimgs" if nested else root
    for split in ("train", "val"):
        rows = []
        for label, category in enumerate(("benign", "malignant")):
            relative = f"{category}/{category}_{split}"
            make_frames(frame_root, relative, 3)
            rows.append(f"/publisher/data/WHBUS/buvimgs/{relative} 3 {label}")
        (root / f"tsm_{split}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return root


@pytest.mark.parametrize("nested", [False, True])
def test_whbus_publisher_paths_and_short_clips(tmp_path, nested):
    root = make_whbus(tmp_path / "WHBUS", nested)
    train, val, audit = load_datasets("whbus", root, num_frames=5, image_size=8)
    assert audit["class_counts"] == {"train": {"benign": 1, "malignant": 1}, "val": {"benign": 1, "malignant": 1}}
    assert len(train) == len(val) == 2
    item = val[0]
    assert item["video"].shape == (3, 5, 8, 8)
    assert item["video"].dtype == torch.float32
    assert item["target"] == 0
    mean = torch.tensor(KINETICS_MEAN).view(3, 1, 1, 1)
    std = torch.tensor(KINETICS_STD).view(3, 1, 1, 1)
    pixels = (item["video"] * std + mean)[0, :, 0, 0]
    expected = torch.tensor([30 + index * 20 for index in sample_indices(3, 5)]) / 255
    assert torch.allclose(pixels, expected)
    assert torch.equal(train[0]["video"], train[0]["video"])
    val.set_epoch(99)
    assert torch.equal(item["video"], val[0]["video"])


@pytest.mark.parametrize("annotation_names", [
    ("imagenet_vid_train_15frames.json", "imagenet_vid_val.json"),
    ("train.json", "val.json"),
])
@pytest.mark.parametrize("from_download_root", [False, True])
def test_miccai_grouping_sparse_annotations_and_published_corrections(tmp_path, annotation_names,
                                                                    from_download_root):
    root = tmp_path / "download" / "extracted" / "miccai_buv"
    rows = {}
    for split, videos in {
        "train": ["benign/ordinary", "benign/x63c9ba1377f35bf6", "benign/x5a1c46ec6377e946",
                  "malignant/2390fbea047347b", "malignant/7a39ab5d4970bf89"],
        "val": ["benign/validation", "malignant/validation"],
    }.items():
        rows[split] = []
        for relative in videos:
            make_frames(root / "rawframes", relative, 3)
            rows[split].append({"id": len(rows[split]), "file_name": f"{relative}/000000.png",
                                "is_vid_train_frame": False})
    # The excluded duplicate may already have been removed from the extracted frames.
    rows["train"].append({"id": 99, "file_name": "benign/x66ef02e7f1b9a0ef/000000.png"})
    for split, filename in zip(("train", "val"), annotation_names):
        (root / filename).write_text(json.dumps({"images": rows[split], "annotations": []}), encoding="utf-8")
    data_root = tmp_path / "download" if from_download_root else root
    train, val, audit = load_datasets("miccai-buv", data_root, num_frames=4, image_size=8)
    assert len(train) == 5 and len(val) == 2
    assert all(len(record.frames) == 3 for record in train.records)
    assert {row.sample_id: row.target for row in train.records}["benign/x63c9ba1377f35bf6"] == 1
    assert audit["corrections"]["train"]["excluded_duplicate"] == ["benign/x66ef02e7f1b9a0ef"]
    assert len(audit["corrections"]["train"]["relabeled_malignant"]) == 2
    assert len(audit["known_same_patient_videos"]["train"]) == 4
    assert audit["annotation_files"] == {split: str(root / filename)
                                         for split, filename in zip(("train", "val"), annotation_names)}
    assert train[0]["video"].shape == (3, 4, 8, 8)


@pytest.mark.parametrize("layout,error", [
    ("multiple_roots", "found 2"),
    ("multiple_pairs", "Multiple MICCAI-BUV annotation pairs"),
    ("mixed_pair", "found 0"),
])
def test_miccai_rejects_ambiguous_or_incomplete_annotations(tmp_path, layout, error):
    if layout == "multiple_roots":
        for directory in (tmp_path / "first", tmp_path / "second"):
            directory.mkdir()
            for filename in ("imagenet_vid_train_15frames.json", "imagenet_vid_val.json"):
                (directory / filename).write_text("{}", encoding="utf-8")
    else:
        filenames = ("imagenet_vid_train_15frames.json", "imagenet_vid_val.json", "train.json", "val.json")
        if layout == "mixed_pair":
            filenames = ("imagenet_vid_train_15frames.json", "val.json")
        for filename in filenames:
            (tmp_path / filename).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        miccai_root(tmp_path)


@pytest.mark.parametrize("replacement,error", [(" 99 0", "Frame count differs"), (" 3 1", "Folder and label disagree")])
def test_whbus_rejects_incorrect_list_metadata(tmp_path, replacement, error):
    root = make_whbus(tmp_path / "WHBUS")
    listing = root / "tsm_train.txt"
    listing.write_text(listing.read_text().replace(" 3 0", replacement), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        load_datasets("whbus", root)


def test_cross_split_video_overlap_is_rejected(tmp_path):
    root = make_whbus(tmp_path / "WHBUS")
    (root / "tsm_val.txt").write_text((root / "tsm_train.txt").read_text(), encoding="utf-8")
    with pytest.raises(ValueError, match="both official splits"):
        load_datasets("whbus", root)


def test_publisher_windows_paths_and_escape_rejection():
    assert relative_source_path(r"C:\dataset\buvimgs\benign\video", "buvimgs") == Path("benign/video")
    with pytest.raises(ValueError, match="Invalid dataset path"):
        relative_source_path("buvimgs/benign/../../other", "buvimgs")
