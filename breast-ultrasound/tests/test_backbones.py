from pathlib import Path

import torch
from torch import nn

from backbone_specs import BACKBONES, backbone_spec
from models import TemporalShift
from run_backbone_queue import make_plan
import train


def test_temporal_shift_respects_clip_boundaries_and_gradients():
    clips = torch.arange(2 * 3 * 8, dtype=torch.float32).reshape(2, 3, 8, 1, 1).requires_grad_()
    shifted = TemporalShift(nn.Identity(), num_frames=3)(clips.flatten(0, 1)).reshape_as(clips)
    assert torch.equal(shifted[:, 0, 0], clips[:, 1, 0])
    assert torch.count_nonzero(shifted[:, -1, 0]) == 0
    assert torch.count_nonzero(shifted[:, 0, 1]) == 0
    assert torch.equal(shifted[:, 1, 1], clips[:, 0, 1])
    assert torch.equal(shifted[:, :, 2:], clips[:, :, 2:])
    shifted.sum().backward()
    assert torch.isfinite(clips.grad).all()
    assert clips.grad[0, 0, 0] == 0 and clips.grad[1, -1, 1] == 0


def test_common_protocol_for_all_models_and_both_datasets():
    for dataset in ("whbus", "miccai-buv"):
        for backbone in BACKBONES:
            _, _, config = train.parse_args(["--dataset", dataset, "--backbone", backbone,
                                             "--protocol", "backbone_v1", "--device", "cpu"])
            assert config["protocol_overrides"] == []
            assert (config["num_frames"], config["image_size"], config["batch_size"]) == (16, 224, 4)
            assert config["normalization"] == backbone_spec(backbone)["normalization"]
            assert f"{backbone}_seed42" in config["output"]


def test_serial_plan_covers_each_dataset_model_seed_once():
    jobs = make_plan(Path("/example"))
    assert len(jobs) == len({job["id"] for job in jobs}) == 36
    assert {job["seed"] for job in jobs} == {42, 43, 44}
    assert jobs[0]["dataset"] == "whbus" and jobs[1]["dataset"] == "miccai-buv"
    assert all("backbone_v1" in job["output"] for job in jobs)
