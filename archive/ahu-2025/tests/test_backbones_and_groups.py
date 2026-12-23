"""Frame encoder compatibility and invariants of representative pooling."""

import io

import pytest
import torch
from torch import nn
from torchvision.models import resnet18

from ahu.common import load_config
from ahu.constants import BACKBONES, CLASSES, TIMM_WEIGHTS
from ahu.engine import model_from_checkpoint
from ahu.models import FrameClassifier, FrameGroupAttention, MaskedPooling, build_model
from ahu.robustness import append_repeated_features


@pytest.fixture(scope="module", autouse=True)
def single_torch_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


@pytest.mark.parametrize("backbone", BACKBONES)
def test_backbone_training_graph_and_offline_checkpoint(backbone):
    if backbone in TIMM_WEIGHTS:
        pytest.importorskip("timm")
    config = load_config("configs/baseline.yaml")
    config["model"].update(backbone=backbone, pooling="group_attention", pretrained=False)
    model = build_model(config)
    batch = torch.randn(1, 3, 3, 64, 64)
    train_mask = torch.tensor([[True, True, False]])
    model(batch, train_mask)["logits"].square().mean().backward()
    gradient = next(model.encoder.parameters()).grad
    assert gradient is not None and torch.isfinite(gradient).all()

    model.eval()
    # Checkpoint reconstruction must use the offline path even if the training
    # configuration specified ImageNet initialization.
    config["model"]["pretrained"] = True
    with io.BytesIO() as handle:
        torch.save({"config": config, "model": model.state_dict()}, handle)
        handle.seek(0)
        restored = model_from_checkpoint(torch.load(handle, weights_only=True), torch.device("cpu"))
    image = torch.randn(1, 1, 3, 224, 224)
    mask = torch.tensor([[True]])
    with torch.inference_mode():
        expected = model(image, mask)["logits"]
        assert expected.shape == (1, len(CLASSES))
        torch.testing.assert_close(restored(image, mask)["logits"], expected)


def test_legacy_resnet_state_dict_keeps_original_paths():
    encoder = resnet18(weights=None)
    encoder.fc = nn.Identity()
    legacy = FrameClassifier(pretrained=False, encoder=encoder, pooling="redundancy_attention")
    config = load_config("configs/redundancy_attention.yaml")
    restored = model_from_checkpoint({"config": config, "model": legacy.state_dict()}, torch.device("cpu"))
    for name, weight in legacy.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], weight)


def test_group_uses_best_representative_and_rejects_transitive_or_semantic_mismatches():
    pool = FrameGroupAttention(2, hidden=1)
    with torch.no_grad():
        pool.scorer[0].weight.copy_(torch.tensor([[0.0, 1.0]]))
        pool.scorer[0].bias.zero_()
        pool.scorer[2].weight.fill_(1.0)
        pool.scorer[2].bias.zero_()
    # A~B and B~C, but A is too far from C. D looks like C and favors another class.
    features = torch.tensor([[[1.0, 0.0], [0.94, 0.34], [0.77, 0.64], [0.77, 0.64], [float("nan"), 0.0]]])
    logits = torch.tensor([[[9.0, 0.0], [9.0, 0.0], [9.0, 0.0], [0.0, 9.0], [0.0, 9.0]]])
    mask = torch.tensor([[True, True, True, True, False]])
    pooled, weights, details = pool(features, mask, logits)
    assert details["group_representatives"].tolist() == [[0, 2, 2, 3, -1]]
    assert weights[0, 1] == weights[0, 4] == 0
    assert weights[0, 2] == weights[0, 3] > weights[0, 0]
    assert torch.isfinite(pooled).all()


def test_group_singletons_match_attention_and_exact_copies_preserve_logits():
    model = FrameClassifier(encoder=nn.Identity(), feature_dim=3, pretrained=False, pooling="group_attention").eval()
    normal = MaskedPooling(3, mode="attention")
    normal.load_state_dict(model.pooling.state_dict())
    features = torch.eye(3).unsqueeze(0)
    mask = torch.tensor([[True, False, True]])
    original = model.classify_features(features, mask)
    _, ordinary_weights = normal(features, mask)
    torch.testing.assert_close(original["weights"], ordinary_weights)
    for index in (0, 2):
        for copies in (1, 2, 4, 8):
            repeated, repeated_mask = append_repeated_features(features, mask, torch.tensor([index]), copies)
            result = model.classify_features(repeated, repeated_mask)
            torch.testing.assert_close(result["logits"], original["logits"], rtol=1e-5, atol=1e-5)
            assert not result["weights"][0, -copies:].any()
    single = model.classify_features(features, torch.tensor([[False, True, False]]))
    assert single["weights"].tolist() == [[0.0, 1.0, 0.0]]
