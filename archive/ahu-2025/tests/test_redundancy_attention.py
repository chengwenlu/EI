"""Synthetic checks for the proposed redundancy-corrected attention pool."""

import copy
import math
import sys

import pytest
import torch
from torch import nn

from ahu.common import load_config
from ahu.models import FrameClassifier, MaskedPooling, RedundancyAwarePooling, build_model


@pytest.fixture(scope="module", autouse=True)
def limit_synthetic_cpu_threads():
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original_threads)


def zero_scores(pool):
    with torch.no_grad():
        for parameter in pool.scorer.parameters():
            parameter.zero_()


@pytest.mark.parametrize("semantic", [True, False])
@torch.inference_mode()
def test_padding_is_excluded_even_when_it_contains_nonfinite_values(semantic):
    torch.manual_seed(7)
    pool = RedundancyAwarePooling(4, hidden=3, semantic=semantic).eval()
    features = torch.randn(2, 4, 4)
    logits = torch.randn(2, 4, 3)
    mask = torch.tensor([[True, True, False, False], [True, False, False, False]])
    expected, expected_weights, _ = pool(features, mask, logits)
    changed = features.clone()
    changed[~mask] = torch.tensor([float("nan"), float("inf"), -float("inf"), 1.0])
    changed_logits = logits.clone()
    changed_logits[~mask] = float("nan")
    actual, weights, diagnostics = pool(changed, mask, changed_logits)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(weights, expected_weights)
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(2))
    assert (weights[~mask] == 0).all()
    assert (diagnostics["base_weights"][~mask] == 0).all()
    assert (diagnostics["redundancy_density"][~mask] == 0).all()
    affinity = diagnostics["redundancy_affinity"]
    valid_pairs = mask.unsqueeze(1) & mask.unsqueeze(2)
    assert (affinity[~valid_pairs] == 0).all()
    assert (affinity.diagonal(dim1=1, dim2=2) == 0).all()
    assert torch.isfinite(affinity).all()


@torch.inference_mode()
def test_singleton_has_unit_weight_and_empty_bag_is_rejected():
    pool = RedundancyAwarePooling(3, hidden=4).eval()
    features = torch.randn(1, 3, 3)
    logits = torch.randn(1, 3, 13)
    mask = torch.tensor([[False, True, False]])
    pooled, weights, diagnostics = pool(features, mask, logits)
    torch.testing.assert_close(pooled, features[:, 1])
    torch.testing.assert_close(weights, torch.tensor([[0.0, 1.0, 0.0]]))
    torch.testing.assert_close(diagnostics["redundancy_density"], weights)
    with pytest.raises(ValueError):
        pool(features, torch.zeros_like(mask), logits)
    with pytest.raises(ValueError):
        pool(features[:, :0], mask[:, :0], logits[:, :0])


@torch.inference_mode()
def test_exact_duplicate_group_mass_is_normalized_at_full_strength():
    pool = RedundancyAwarePooling(2, hidden=3, strength=1.0, learnable=False).eval()
    zero_scores(pool)
    features = torch.tensor([[[1.0, 0.0]] * 4 + [[0.0, 1.0]]])
    mask = torch.ones(1, 5, dtype=torch.bool)
    logits = torch.zeros(1, 5, 3)
    pooled, weights, diagnostics = pool(features, mask, logits)
    torch.testing.assert_close(diagnostics["redundancy_density"], torch.tensor([[4.0, 4.0, 4.0, 4.0, 1.0]]))
    torch.testing.assert_close(weights, torch.tensor([[0.125, 0.125, 0.125, 0.125, 0.5]]))
    torch.testing.assert_close(pooled, torch.tensor([[0.5, 0.5]]))
    torch.testing.assert_close(diagnostics["base_weights"], torch.full((1, 5), 0.2))


@torch.inference_mode()
def test_duplicate_group_can_retain_high_weight_from_its_importance_score():
    pool = RedundancyAwarePooling(2, hidden=3, strength=1.0, learnable=False).eval()
    zero_scores(pool)
    # Route the first feature through one hidden unit, producing log(4) for
    # the repeated group and zero for the orthogonal singleton group.
    pool.scorer[0].weight[0, 0] = 1.0
    pool.scorer[2].weight[0, 0] = math.log(4) / math.tanh(1)
    features = torch.tensor([[[1.0, 0.0]] * 4 + [[0.0, 1.0]]])
    mask = torch.ones(1, 5, dtype=torch.bool)
    pooled, weights, _ = pool(features, mask, torch.zeros(1, 5, 3))
    torch.testing.assert_close(weights[:, :4].sum(dim=1), torch.tensor([0.8]))
    torch.testing.assert_close(pooled, torch.tensor([[0.8, 0.2]]))


@torch.inference_mode()
def test_semantic_disagreement_reduces_correction_for_visually_identical_frames():
    visual = RedundancyAwarePooling(2, hidden=3, strength=1.0, learnable=False, semantic=False).eval()
    semantic = RedundancyAwarePooling(2, hidden=3, strength=1.0, learnable=False, semantic=True).eval()
    zero_scores(visual)
    zero_scores(semantic)
    features = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    logits = torch.tensor([[[12.0, -12.0], [-12.0, 12.0], [12.0, -12.0]]])
    _, visual_weights, visual_diagnostics = visual(features, mask)
    _, semantic_weights, semantic_diagnostics = semantic(features, mask, logits)
    torch.testing.assert_close(visual_diagnostics["redundancy_density"], torch.tensor([[2.0, 2.0, 1.0]]))
    torch.testing.assert_close(semantic_diagnostics["redundancy_density"], torch.ones(1, 3))
    torch.testing.assert_close(visual_weights, torch.tensor([[0.25, 0.25, 0.5]]))
    torch.testing.assert_close(semantic_weights, torch.full((1, 3), 1.0 / 3))


@pytest.mark.parametrize("semantic", [True, False])
@pytest.mark.parametrize("learnable,strength", [(True, 0.5), (False, 1.0)])
@torch.inference_mode()
def test_uniform_repetition_preserves_pooling_with_mixed_zero_features(semantic, learnable, strength):
    torch.manual_seed(17)
    pool = RedundancyAwarePooling(3, hidden=4, strength=strength, learnable=learnable, semantic=semantic).eval()
    features = torch.tensor([
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    ])
    mask = torch.tensor([[True, True, True, True], [True, True, True, False]])
    head = nn.Linear(3, 5)
    logits = head(features)
    pooled, weights, diagnostics = pool(features, mask, logits)
    repeated, repeated_weights, _ = pool(
        features.repeat_interleave(3, dim=1),
        mask.repeat_interleave(3, dim=1),
        logits.repeat_interleave(3, dim=1),
    )
    torch.testing.assert_close(repeated, pooled)
    torch.testing.assert_close(repeated_weights.reshape(2, 4, 3).sum(dim=2), weights)
    torch.testing.assert_close(diagnostics["redundancy_density"][0, :2], torch.tensor([2.0, 2.0]))


@torch.inference_mode()
def test_frame_permutation_preserves_prediction_and_permutes_weights():
    torch.manual_seed(18)
    pool = RedundancyAwarePooling(3, hidden=4).eval()
    features = torch.randn(2, 4, 3)
    features[:, 1] = features[:, 0]
    logits = nn.Linear(3, 5)(features)
    mask = torch.tensor([[True, True, True, False], [True, True, True, True]])
    permutation = torch.tensor([2, 0, 3, 1])
    pooled, weights, diagnostics = pool(features, mask, logits)
    permuted, permuted_weights, permuted_diagnostics = pool(features[:, permutation], mask[:, permutation], logits[:, permutation])
    torch.testing.assert_close(permuted, pooled)
    torch.testing.assert_close(permuted_weights, weights[:, permutation])
    expected_affinity = diagnostics["redundancy_affinity"][:, permutation][:, :, permutation]
    torch.testing.assert_close(permuted_diagnostics["redundancy_affinity"], expected_affinity)


@torch.inference_mode()
def test_zero_strength_matches_existing_attention_with_identical_scorer():
    torch.manual_seed(19)
    ordinary = MaskedPooling(3, mode="attention", hidden=4).eval()
    corrected = RedundancyAwarePooling(3, hidden=4, strength=0.0, learnable=False).eval()
    corrected.scorer.load_state_dict(ordinary.scorer.state_dict())
    features = torch.randn(2, 5, 3)
    mask = torch.tensor([[True, True, True, False, False], [True, True, True, True, True]])
    logits = torch.randn(2, 5, 13)
    expected, expected_weights = ordinary(features, mask)
    actual, weights, _ = corrected(features, mask, logits)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(weights, expected_weights)


def test_only_one_parameter_is_added_to_the_ordinary_attention_pool():
    ordinary = MaskedPooling(5, mode="attention", hidden=4)
    corrected = RedundancyAwarePooling(5, hidden=4)
    ordinary_parameters = sum(value.numel() for value in ordinary.parameters())
    corrected_parameters = sum(value.numel() for value in corrected.parameters())
    assert corrected_parameters == ordinary_parameters + 1
    assert corrected.strength_logit.numel() == 1
    assert corrected.strength_logit.requires_grad


def test_backward_is_finite_and_redundancy_estimates_are_detached():
    torch.manual_seed(23)
    pool = RedundancyAwarePooling(2, hidden=3)
    features = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]], requires_grad=True)
    logits = torch.zeros(1, 3, 3, requires_grad=True)
    mask = torch.ones(1, 3, dtype=torch.bool)
    pooled, weights, diagnostics = pool(features, mask, logits)
    assert not diagnostics["redundancy_density"].requires_grad
    assert not diagnostics["redundancy_affinity"].requires_grad
    (pooled.square().sum() + weights[0, 0]).backward()
    assert torch.isfinite(features.grad).all()
    assert logits.grad is None
    assert pool.strength_logit.grad is not None
    assert torch.isfinite(pool.strength_logit.grad)
    assert pool.strength_logit.grad.abs() > 0
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in pool.scorer.parameters())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_low_precision_inputs_keep_redundancy_calculations_finite(dtype):
    pool = RedundancyAwarePooling(3, hidden=4).eval()
    features = torch.tensor([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=dtype)
    logits = torch.tensor([[[1000.0, -1000.0], [1000.0, -1000.0], [-1000.0, 1000.0]]], dtype=dtype)
    mask = torch.ones(1, 3, dtype=torch.bool)
    pooled, weights, diagnostics = pool(features, mask, logits)
    assert pooled.dtype == dtype
    assert weights.dtype == torch.float32
    assert diagnostics["redundancy_density"].dtype == torch.float32
    assert torch.isfinite(pooled).all()
    assert torch.isfinite(weights).all()
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(1))


class AveragingEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.valid_count = None

    def forward(self, frames):
        self.valid_count = len(frames)
        return frames.mean(dim=(-1, -2))


@torch.inference_mode()
def test_classifier_masks_padding_and_exposes_diagnostics_under_cpu_autocast():
    encoder = AveragingEncoder()
    model = FrameClassifier(encoder=encoder, feature_dim=3, pretrained=False, pooling="redundancy_attention").eval()
    frames = torch.rand(2, 3, 3, 8, 8)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    frames[~mask] = float("nan")
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        result = model(frames, mask)
    assert encoder.valid_count == 3
    assert result["logits"].shape == (2, 13)
    assert result["redundancy_affinity"].shape == (2, 3, 3)
    assert torch.isfinite(result["logits"]).all()
    assert (result["weights"][~mask] == 0).all()
    assert (result["features"][~mask] == 0).all()


@torch.inference_mode()
def test_new_configuration_builds_and_restores_model_with_fixed_ablation_settings():
    config = copy.deepcopy(load_config("configs/redundancy_attention.yaml"))
    config["model"].update(redundancy_strength=1.0, redundancy_learnable=False, redundancy_semantic=False)
    model = build_model(config, initialize_encoder=False).eval()
    assert isinstance(model.pooling, RedundancyAwarePooling)
    result = model(torch.rand(1, 2, 3, 32, 32), torch.tensor([[True, False]]))
    torch.testing.assert_close(result["correction_strength"], torch.tensor(1.0))
    assert result["weights"].tolist() == [[1.0, 0.0]]
    restored = build_model(config, initialize_encoder=False).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(restored.pooling.correction_strength, model.pooling.correction_strength)


def test_training_entrypoint_loads_new_configuration_without_running_training(monkeypatch):
    import ahu.engine
    import train

    captured = {}
    monkeypatch.setattr(ahu.engine, "run_training", lambda config, resume: captured.update(config=config))
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", "configs/redundancy_attention.yaml", "--seed", "7"])
    train.main()
    assert captured["config"]["model"]["pooling"] == "redundancy_attention"
    assert captured["config"]["model"]["redundancy_semantic"] is True
    assert captured["config"]["model"]["redundancy_learnable"] is True
    assert captured["config"]["train"]["output"] == "runs/redundancy_attention_seed7"


@pytest.mark.parametrize("settings", [
    {"threshold": 1.0},
    {"threshold": -0.1},
    {"threshold": float("nan")},
    {"strength": -0.1, "learnable": False},
    {"strength": 1.1, "learnable": False},
    {"strength": float("inf"), "learnable": False},
    {"strength": 0.0, "learnable": True},
    {"strength": 1.0, "learnable": True},
])
def test_invalid_module_settings_are_rejected(settings):
    with pytest.raises(ValueError):
        RedundancyAwarePooling(3, hidden=4, **settings)


def test_semantic_pool_requires_matching_frame_logits():
    pool = RedundancyAwarePooling(3, hidden=4)
    features = torch.zeros(1, 2, 3)
    mask = torch.ones(1, 2, dtype=torch.bool)
    with pytest.raises(ValueError):
        pool(features, mask)
    with pytest.raises(ValueError):
        pool(features, mask, torch.zeros(1, 3, 13))


@pytest.mark.parametrize("scale", [1e-35, 1.0, 1e35])
@torch.inference_mode()
def test_exact_copies_are_counted_near_strict_threshold_at_extreme_scales(scale):
    pool = RedundancyAwarePooling(2, hidden=3, threshold=1 - 1e-10,
                                 strength=1.0, learnable=False).eval()
    zero_scores(pool)
    features = torch.tensor([[[scale, 0.0], [scale, 0.0], [0.0, scale]]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    _, weights, diagnostics = pool(features, mask, torch.zeros(1, 3, 13))
    torch.testing.assert_close(diagnostics["redundancy_density"], torch.tensor([[2.0, 2.0, 1.0]]))
    torch.testing.assert_close(weights, torch.tensor([[0.25, 0.25, 0.5]]))


def test_classifier_backward_reaches_encoder_shared_head_and_pool_without_optimizer_step():
    torch.manual_seed(31)
    encoder = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 3))
    model = FrameClassifier(encoder=encoder, feature_dim=3, pretrained=False, pooling="redundancy_attention")
    result = model(torch.rand(2, 3, 3, 8, 8), torch.tensor([[True, True, False], [True, True, True]]))
    nn.functional.cross_entropy(result["logits"], torch.tensor([0, 2])).backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())


@torch.inference_mode()
def test_shared_frame_classifier_avoids_half_precision_overflow_before_softmax():
    model = FrameClassifier(num_classes=3, encoder=nn.Identity(), feature_dim=2,
                            pretrained=False, pooling="redundancy_attention").half().eval()
    zero_scores(model.pooling)
    model.head.weight.copy_(torch.tensor([[100.0, -100.0], [-100.0, 100.0], [0.0, 0.0]]))
    model.head.bias.zero_()
    features = torch.tensor([[[1000.0, -1000.0], [-1000.0, 1000.0]]], dtype=torch.float16)
    result = model.classify_features(features, torch.ones(1, 2, dtype=torch.bool))
    assert torch.isfinite(result["logits"]).all()
    torch.testing.assert_close(result["weights"], torch.tensor([[0.5, 0.5]]))
