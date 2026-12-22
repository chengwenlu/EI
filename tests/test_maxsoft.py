"""Check the specified surrogate gradient, independently of max's derivative."""

import io

import pytest
import torch
from torch import nn

from ahu.common import load_config, validate_model_config
from ahu.engine import model_from_checkpoint
from ahu.models import FrameClassifier, MaxsoftPooling, build_model


@pytest.fixture(scope="module", autouse=True)
def limit_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("density", ["none", "visual", "visual_class"])
def test_forward_is_classwise_max_and_padding_has_zero_gradient(density):
    pool = MaxsoftPooling(density=density)
    features = torch.tensor([[[1., 0.], [0., 1.], [float("nan"), float("inf")]]], requires_grad=True)
    scores = torch.tensor([[[3., -2., 1.], [1., 4., 2.], [float("nan")] * 3]], requires_grad=True)
    mask = torch.tensor([[True, True, False]])
    result = pool(features, mask, scores)
    torch.testing.assert_close(result["logits"], torch.tensor([[3., 4., 2.]]), rtol=0, atol=0)
    assert result["evidence_frame_indices"].tolist() == [[0, 1, 1]]
    assert result["weights"] is None
    assert result["redundancy_density"].tolist() == [[1., 1., 0.]]
    expected = scores.detach()[:, :2].softmax(dim=1)
    upstream = torch.tensor([[2., -3., 0.5]])
    result["logits"].backward(upstream)
    torch.testing.assert_close(scores.grad[:, :2], expected * upstream.unsqueeze(1))
    assert (scores.grad[:, 2] == 0).all()
    assert features.grad is None
    assert not result["gradient_weights"].requires_grad
    assert not result["redundancy_density"].requires_grad


@pytest.mark.parametrize("strength", [0.0, 1.0, 0.4])
def test_density_correction_backward_matches_the_formula(strength):
    features = torch.tensor([[[1., 0.], [1., 0.], [0., 1.]]])
    scores = torch.tensor([[[3., 1.], [3., 1.], [0., 2.]]], requires_grad=True)
    mask = torch.ones(1, 3, dtype=torch.bool)
    result = MaxsoftPooling("visual_class", beta=0.7, strength=strength)(features, mask, scores)
    torch.testing.assert_close(result["redundancy_density"], torch.tensor([[2., 2., 1.]]))
    expected = (0.7 * scores.detach() - strength * torch.tensor([[[2.], [2.], [1.]]]).log()).softmax(dim=1)
    result["logits"].sum().backward()
    torch.testing.assert_close(scores.grad, expected)
    torch.testing.assert_close(scores.grad.sum(dim=1), torch.ones(1, 2))


@pytest.mark.parametrize("copies", [1, 2, 4, 8])
def test_exact_disjoint_groups_preserve_their_total_surrogate_gradient(copies):
    pool = MaxsoftPooling("visual_class")
    features = torch.eye(2).unsqueeze(0)
    scores = torch.tensor([[[2., 0.], [0., 1.]]], requires_grad=True)
    mask = torch.ones(1, 2, dtype=torch.bool)
    original = pool(features, mask, scores)
    original["logits"].sum().backward()
    repeated_features = torch.cat((features, features[:, :1].expand(-1, copies, -1)), dim=1)
    repeated_scores = torch.cat((scores.detach(), scores.detach()[:, :1].expand(-1, copies, -1)), dim=1).requires_grad_()
    repeated = pool(repeated_features, torch.ones(1, 2 + copies, dtype=torch.bool), repeated_scores)
    torch.testing.assert_close(repeated["logits"], original["logits"], rtol=0, atol=0)
    repeated["logits"].sum().backward()
    torch.testing.assert_close(repeated_scores.grad[:, 0] + repeated_scores.grad[:, 2:].sum(dim=1), scores.grad[:, 0])
    torch.testing.assert_close(repeated_scores.grad[:, 1], scores.grad[:, 1])


def test_class_agreement_changes_only_the_backward_and_singleton_is_supported():
    features = torch.tensor([[[1., 0.], [1., 0.]]])
    scores = torch.tensor([[[8., 0.], [0., 8.]]])
    mask = torch.ones(1, 2, dtype=torch.bool)
    visual = MaxsoftPooling("visual")(features, mask, scores)
    semantic = MaxsoftPooling("visual_class")(features, mask, scores)
    torch.testing.assert_close(visual["logits"], semantic["logits"], rtol=0, atol=0)
    assert (semantic["redundancy_density"] < visual["redundancy_density"]).all()
    result = MaxsoftPooling("visual_class")(features, torch.tensor([[False, True]]), scores)
    assert result["evidence_frame_indices"].tolist() == [[1, 1]]
    assert result["gradient_weights"].tolist() == [[[0., 0.], [1., 1.]]]
    with pytest.raises(ValueError, match="at least one"):
        MaxsoftPooling()(features, torch.zeros_like(mask), scores)


@pytest.mark.parametrize("key,value", [
    ("maxsoft_density", "invalid"), ("maxsoft_beta", 0), ("maxsoft_beta", float("nan")),
    ("maxsoft_strength", -1), ("maxsoft_strength", True), ("maxsoft_threshold", 1.0),
])
def test_invalid_maxsoft_configuration_is_rejected(key, value):
    config = load_config("configs/v3.yaml")
    config["model"][key] = value
    with pytest.raises(ValueError):
        validate_model_config(config["model"])


@pytest.mark.parametrize("backbone", ["resnet18", "mambaout_tiny"])
def test_v3_encoder_head_gradients_amp_and_checkpoint(backbone):
    if backbone == "mambaout_tiny":
        pytest.importorskip("timm")
    config = load_config("configs/v3.yaml")
    config["model"].update(backbone=backbone, pretrained=False)
    model = build_model(config)
    frames = torch.randn(1, 3, 3, 64, 64)
    mask = torch.tensor([[True, False, True]])
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        result = model(frames, mask)
    assert result["logits"].dtype == result["gradient_weights"].dtype == torch.float32
    result["logits"].square().mean().backward()
    assert torch.isfinite(model.head.weight.grad).all() and model.head.weight.grad.abs().sum() > 0
    encoder_grad = next(model.encoder.parameters()).grad
    assert torch.isfinite(encoder_grad).all() and encoder_grad.abs().sum() > 0
    model.eval()
    with io.BytesIO() as handle:
        torch.save({"config": config, "model": model.state_dict()}, handle)
        handle.seek(0)
        restored = model_from_checkpoint(torch.load(handle, weights_only=True), torch.device("cpu"))
    with torch.inference_mode():
        torch.testing.assert_close(model(frames, mask)["logits"], restored(frames, mask)["logits"])


def test_three_maxsoft_variants_share_initialization_and_hard_predictions():
    models = []
    for density in ("none", "visual", "visual_class"):
        torch.manual_seed(42)
        models.append(FrameClassifier(encoder=nn.Identity(), feature_dim=2, pretrained=False,
                                      pooling="maxsoft", maxsoft_density=density))
    features = torch.tensor([[[1., 0.], [1., 0.], [0., 1.]]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    original = models[0].classify_features(features, mask)
    for model in models[1:]:
        torch.testing.assert_close(model.head.weight, models[0].head.weight, rtol=0, atol=0)
        result = model.classify_features(features, mask)
        torch.testing.assert_close(result["logits"], original["logits"], rtol=0, atol=0)
        assert not torch.allclose(result["gradient_weights"], original["gradient_weights"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Local CUDA is unavailable")
def test_maxsoft_cuda_amp_surrogate():
    model = FrameClassifier(encoder=nn.Identity(), feature_dim=2, pretrained=False,
                            pooling="maxsoft", maxsoft_density="visual_class").cuda()
    mask = torch.ones(1, 3, dtype=torch.bool, device="cuda")
    features = torch.randn(1, 3, 2, device="cuda", requires_grad=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        result = model.classify_features(features, mask)
    result["logits"].sum().backward()
    assert result["logits"].dtype == torch.float32 and torch.isfinite(features.grad).all()
