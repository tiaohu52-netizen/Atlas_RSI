from __future__ import annotations

import pytest
import torch

from atlas_runtime.parameter_intervention import ParameterNoiseSpec, apply_parameter_noise

METRIC_INLINE_LIMIT = 200_000


def test_seeded_noise_is_reproducible_and_restored_after_context():
    original = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    left = torch.nn.Parameter(original.clone())
    right = torch.nn.Parameter(original.clone())
    spec = ParameterNoiseSpec("weight", 3, 19, "gaussian", 0.2, 731)

    with apply_parameter_noise({"weight": left}, [spec], METRIC_INLINE_LIMIT) as intervention:
        left_changed = left.detach().clone()
        assert torch.equal(left_changed[:].flatten()[:3], original.flatten()[:3])
        assert intervention.readings[0]["numel"] == 16
        assert intervention.readings[0]["delta_norm"] > 0
    with apply_parameter_noise({"weight": right}, [spec], METRIC_INLINE_LIMIT):
        right_changed = right.detach().clone()

    assert torch.equal(left_changed, right_changed)
    assert torch.equal(left.detach(), original)
    assert torch.equal(right.detach(), original)


def test_relative_rms_noise_uses_explicit_fraction_of_block_rms():
    weight = torch.nn.Parameter(torch.full((32,), 4.0))
    before = weight.detach().clone()
    spec = ParameterNoiseSpec("weight", 0, 32, "gaussian", 0.25, 19, "relative_rms")

    with apply_parameter_noise({"weight": weight}, [spec], METRIC_INLINE_LIMIT) as intervention:
        target = before.float().square().mean().sqrt() * 0.25
        observed = (weight.detach() - before).float().square().mean().sqrt()
        assert observed.item() == pytest.approx(target.item(), rel=1e-5)
        assert intervention.readings[0]["strength_mode"] == "relative_rms"
    assert torch.equal(weight.detach(), before)


def test_uniform_and_constant_noise_are_bounded_and_reversible():
    for distribution in ("uniform", "constant"):
        weight = torch.nn.Parameter(torch.zeros(64))
        with apply_parameter_noise({"weight": weight}, [
            ParameterNoiseSpec("weight", 8, 56, distribution, 0.1, 4),
        ], METRIC_INLINE_LIMIT):
            changed = weight.detach().clone()
            assert torch.equal(changed[:8], torch.zeros(8))
            assert torch.equal(changed[56:], torch.zeros(8))
            if distribution == "uniform":
                assert changed[8:56].abs().max() <= 0.1
            else:
                assert torch.equal(changed[8:56], torch.full((48,), 0.1))
        assert torch.equal(weight.detach(), torch.zeros(64))


def test_drop_noise_probability_is_validated_and_changes_only_selected_block():
    weight = torch.nn.Parameter(torch.ones(2048))
    before = weight.detach().clone()
    spec = ParameterNoiseSpec("weight", 128, 1920, "drop", 0.5, 88)

    with apply_parameter_noise({"weight": weight}, [spec], METRIC_INLINE_LIMIT) as intervention:
        assert torch.all((weight[128:1920] == 0) | (weight[128:1920] == 1))
        assert set(weight[:128].tolist()) == {1.0}
        assert set(weight[1920:].tolist()) == {1.0}
        assert 0.35 < intervention.readings[0]["zero_share_after"] < 0.65
    assert torch.equal(weight.detach(), before)


def test_invalid_later_spec_does_not_leave_earlier_block_modified():
    weight = torch.nn.Parameter(torch.ones(16))
    before = weight.detach().clone()
    specs = [
        ParameterNoiseSpec("weight", 0, 8, "constant", 2.0, 1),
        ParameterNoiseSpec("weight", 12, 20, "gaussian", 1.0, 2),
    ]
    with pytest.raises(ValueError, match="invalid flat block"):
        with apply_parameter_noise({"weight": weight}, specs, METRIC_INLINE_LIMIT):
            pass
    assert torch.equal(weight.detach(), before)


def test_overlapping_blocks_are_rejected_before_any_mutation():
    weight = torch.nn.Parameter(torch.ones(16))
    before = weight.detach().clone()
    specs = [
        ParameterNoiseSpec("weight", 0, 8, "constant", 2.0, 1),
        ParameterNoiseSpec("weight", 7, 12, "gaussian", 1.0, 2),
    ]
    with pytest.raises(ValueError, match="overlapping"):
        with apply_parameter_noise({"weight": weight}, specs, METRIC_INLINE_LIMIT):
            pass
    assert torch.equal(weight.detach(), before)


def test_exception_inside_intervention_restores_all_blocks():
    weight = torch.nn.Parameter(torch.arange(32, dtype=torch.float32))
    before = weight.detach().clone()
    with pytest.raises(RuntimeError, match="sentinel"):
        with apply_parameter_noise({"weight": weight}, [
            ParameterNoiseSpec("weight", 4, 28, "gaussian", 1.0, 3),
        ], METRIC_INLINE_LIMIT):
            assert not torch.equal(weight.detach(), before)
            raise RuntimeError("sentinel")
    assert torch.equal(weight.detach(), before)


def test_invalid_distribution_strength_and_integer_parameters_are_rejected():
    weight = torch.ones(16, dtype=torch.int8)
    with pytest.raises(TypeError, match="floating dtype"):
        with apply_parameter_noise({"weight": weight}, [
            ParameterNoiseSpec("weight", 0, 8, "gaussian", 1.0, 1),
        ], METRIC_INLINE_LIMIT):
            pass

    float_weight = torch.nn.Parameter(torch.ones(16))
    for spec in [
        ParameterNoiseSpec("weight", 0, 8, "poisson", 1.0, 1),
        ParameterNoiseSpec("weight", 0, 8, "drop", 1.1, 1),
        ParameterNoiseSpec("weight", 0, 8, "constant", float("nan"), 1),
    ]:
        with pytest.raises((ValueError, TypeError)):
            with apply_parameter_noise({"weight": float_weight}, [spec], METRIC_INLINE_LIMIT):
                pass
    assert torch.equal(float_weight.detach(), torch.ones(16))
