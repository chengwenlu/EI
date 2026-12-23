import torch
from torch import nn
import pytest

from ahu.dataset import AHUDataset, collate_samples
from ahu.models import FrameClassifier, MaskedPooling
from ahu.robustness import append_repeated_features, select_anchors


@pytest.mark.parametrize("mode", ["mean", "attention"])
@torch.inference_mode()
def test_masks_and_uniform_repetition(mode):
    torch.manual_seed(42)
    pool = MaskedPooling(4, mode, hidden=3).eval()
    features = torch.randn(2, 3, 4)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    pooled, weights = pool(features, mask)
    changed = features.clone()
    changed[~mask] = 100000
    changed_pooled, _ = pool(changed, mask)
    torch.testing.assert_close(changed_pooled, pooled)
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(2))
    assert (weights[~mask] == 0).all()
    repeated, _ = pool(features.repeat_interleave(2, dim=1), mask.repeat_interleave(2, dim=1))
    torch.testing.assert_close(repeated, pooled)
    with pytest.raises(ValueError, match="at least one"):
        pool(features, torch.zeros_like(mask))


class CountingEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.count = None

    def forward(self, images):
        self.count = len(images)
        return images.mean(dim=(-1, -2))


@torch.inference_mode()
def test_invalid_frames_never_enter_encoder():
    encoder = CountingEncoder()
    model = FrameClassifier(encoder=encoder, feature_dim=3, pretrained=False).eval()
    frames = torch.randn(2, 4, 3, 8, 8)
    mask = torch.tensor([[True, True, False, False], [True, False, False, False]])
    result = model(frames, mask)
    assert encoder.count == 3
    assert result["logits"].shape == (2, 13)
    assert (result["features"][~mask] == 0).all()


@torch.inference_mode()
def test_real_resnet_forward_without_weights_or_training():
    model = FrameClassifier(pretrained=False, pooling="attention").eval()
    result = model(torch.rand(1, 2, 3, 32, 32), torch.tensor([[True, False]]))
    assert result["logits"].shape == (1, 13)
    assert result["weights"].tolist() == [[1.0, 0.0]]


def test_dataset_pads_with_mask_and_preserves_labels(tiny_manifest, tiny_data):
    dataset = AHUDataset(tiny_manifest, tiny_data, "all", num_frames=8, image_size=16)
    sample = dataset[0]
    assert sample["frames"].shape == (8, 3, 16, 16)
    assert sample["mask"].sum() == 3
    assert (sample["frames"][~sample["mask"]] == 0).all()
    assert sample["target"] == 0
    batch = collate_samples([sample, dataset[1]])
    assert batch["frames"].shape == (2, 8, 3, 16, 16)
    assert len(batch["frame_paths"][0]) == 3


@torch.inference_mode()
def test_targeted_repetition_retains_every_original_feature():
    features = torch.arange(24.0).reshape(2, 4, 3)
    mask = torch.tensor([[True, True, True, False], [True, False, False, False]])
    anchors = select_anchors(["123", "999"], mask)
    assert torch.equal(anchors, select_anchors(["123", "999"], mask))
    new_features, new_mask = append_repeated_features(features, mask, anchors, 4)
    torch.testing.assert_close(new_features[:, :4], features)
    assert torch.equal(new_mask[:, :4], mask)
    assert new_mask[:, 4:].all()
    for index in range(2):
        torch.testing.assert_close(new_features[index, 4:], features[index, anchors[index]].expand(4, -1))


@torch.inference_mode()
def test_repetition_group_mass_matches_mean_pooling():
    features = torch.tensor([[[1.0], [5.0], [8.0]]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    repeated, new_mask = append_repeated_features(features, mask, torch.tensor([0]), 3)
    pooled, weights = MaskedPooling(1, "mean")(repeated, new_mask)
    torch.testing.assert_close(pooled, torch.tensor([[17.0 / 6]]))
    torch.testing.assert_close(weights[0, 0] + weights[0, -3:].sum(), torch.tensor(4.0 / 6))
