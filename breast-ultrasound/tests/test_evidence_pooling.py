from pathlib import Path

import pytest
import torch

import train
from evidence_pooling import EvidencePool, POOLING, SupportedTemporalPool, lateral_contrast
from models import build_backbone
from run_pooling_ablation import paired_changes, pooling_plan


def test_reference_is_horizontal_symmetric_and_has_no_artificial_border():
    x = torch.tensor([[[[[1., 2., 3., 4., 5., 6.]]]]])
    contrast = lateral_contrast(x)
    assert contrast[..., 0].item() == 1 - (3 + 4 + 5) / 3
    torch.testing.assert_close(contrast.flip(-1), lateral_contrast(x.flip(-1)))
    torch.testing.assert_close(lateral_contrast(x + 10), contrast)
    for width in (1, 2, 14):
        rows = torch.arange(4.).view(1, 1, 1, 4, 1).expand(-1, -1, -1, -1, width)
        assert torch.count_nonzero(lateral_contrast(rows)) == 0


def test_temporal_support_reduces_duplicate_votes_and_protects_short_runs():
    pool = SupportedTemporalPool(3)
    # Four near-identical views, two complementary views and one isolated outlier.
    z = torch.eye(3)[[0, 0, 0, 0, 1, 1, 2]].unsqueeze(0)
    weights = pool.weights(z)
    assert weights[0, 4] > weights[0, 0] > weights[0, 6]
    assert weights.min() >= 0.5 / z.shape[1]
    torch.testing.assert_close(weights.sum(1), torch.ones(1))
    torch.testing.assert_close(weights.flip(1), pool.weights(z.flip(1)))
    torch.testing.assert_close(pool.weights(torch.ones(1, 16, 3)), torch.full((1, 16), 1 / 16))
    torch.testing.assert_close(pool.weights(z[:, :1]), torch.ones(1, 1))


def test_factorial_initialization_is_independent_of_other_branch_and_preserves_rng():
    rng = torch.get_rng_state()
    a, b, ab = (EvidencePool(8, name, 42) for name in ("lateral", "support", "both"))
    assert torch.equal(torch.get_rng_state(), rng)
    torch.testing.assert_close(ab.spatial.state_dict(), a.spatial.state_dict())
    torch.testing.assert_close(ab.temporal.state_dict(), b.temporal.state_dict())
    x = torch.randn(2, 8, 16, 3, 9, requires_grad=True)
    torch.testing.assert_close(a(x), x.mean((2, 3, 4), keepdim=True))
    torch.testing.assert_close(ab(x), b(x))
    torch.testing.assert_close(ab(x)[:1], ab(x[:1]))
    ab(x).square().sum().backward()
    for branch in (ab.spatial, ab.temporal):
        assert branch.score.weight.grad.abs().sum() > 0
    assert torch.isfinite(x.grad).all()


def test_mc3_head_lr_and_state_roundtrip():
    config = train.parse_args(["--dataset", "whbus", "--backbone", "mc3_18",
                               "--pooling", "both", "--device", "cpu"])[2]
    model = build_backbone("mc3_18", "none", dropout=0.3, pooling="both")
    optimizer = train.create_optimizer(model, config)
    heads = {id(p) for g in optimizer.param_groups if g["name"].startswith("head") for p in g["params"]}
    assert heads == {id(p) for module in (model.avgpool, model.fc) for p in module.parameters()}
    assert sum(p.numel() for p in model.avgpool.parameters()) == 32848
    model.eval()
    y = model(torch.randn(1, 3, 4, 64, 64))
    assert y.shape == (1, 2) and torch.isfinite(y).all()
    y.sum().backward()
    optimizer.step()
    restored = EvidencePool(512, "both", 42)
    restored.load_state_dict(model.avgpool[0].state_dict(), strict=True)
    x = torch.randn(1, 512, 16, 14, 14)
    torch.testing.assert_close(restored(x), model.avgpool(x))


def test_pooling_config_and_output_isolation():
    for dataset in ("whbus", "miccai-buv"):
        outputs = set()
        for variant in POOLING:
            config = train.parse_args(["--dataset", dataset, "--backbone", "mc3_18",
                                       "--pooling", variant, "--device", "cpu"])[2]
            path = Path(config["output"])
            assert path.parent.name == ("backbone_v1" if variant == "mean" else "pooling_v1")
            assert config["protocol_overrides"] == []
            outputs.add(path)
        assert len(outputs) == len(POOLING)
    with pytest.raises(SystemExit):
        train.parse_args(["--dataset", "whbus", "--backbone", "r3d18", "--pooling", "both"])


def test_plan_reuses_only_the_original_mc3_runs_and_tracks_both_error_directions():
    base, jobs = pooling_plan(Path("/example"))
    assert len(base) == 2 and len(jobs) == 6
    assert len({j["output"] for j in base + jobs}) == 8
    for job in jobs:
        assert job["seed"] == 42 and job["backbone"] == "mc3_18"
        assert job["pooling"] in ("lateral", "support", "both")
        config = train.parse_args(["--dataset", job["dataset"], "--backbone", job["backbone"],
                                   "--pooling", job["pooling"], "--device", "cpu"])[2]
        assert Path(config["output"]).parts[-3:] == Path(job["output"]).parts[-3:]
    before = {"case1": (0, 1), "case2": (1, 1), "case3": (0, 0)}
    after = {"case2": (1, 0), "case1": (0, 0), "case3": (0, 0)}
    assert paired_changes(before, after) == dict(corrected_fp=1, new_fp=0, corrected_fn=0, new_fn=1)
    with pytest.raises(ValueError):
        paired_changes(before, dict(after, case1=(1, 0)))
