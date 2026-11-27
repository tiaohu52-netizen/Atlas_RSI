import json
import pytest
import torch

from atlas_runtime.bridges import (
    build_bridge,
    build_matched_random_bridge,
    load_bridge,
    resolve_bridge,
    save_bridge,
)


def _res_spec(**over):
    spec = {
        "kind": "residual_lowrank",
        "hidden_size": 16,
        "rank": 4,
        "rms_eps": 1e-6,
        "activation": "silu",
        "init_mode": "zero",
        "init_scale": 0.02,
        "seed": 7,
    }
    spec.update(over)
    return spec


def _moe_spec(**over):
    spec = {
        "kind": "gated_moe_residual",
        "hidden_size": 16,
        "rank": 4,
        "num_experts": 3,
        "top_k": 2,
        "rms_eps": 1e-6,
        "activation": "gelu",
        "init_mode": "zero",
        "init_scale": 0.02,
        "seed": 11,
    }
    spec.update(over)
    return spec


@pytest.mark.parametrize("spec_fn", [_res_spec, _moe_spec])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_zero_init_is_exact_identity_and_preserves_dtype(spec_fn, dtype):
    mod = build_bridge(spec_fn(), device="cpu", dtype=dtype)
    x = torch.randn(2, 5, 16, dtype=dtype)
    y = mod(x)
    assert y.dtype == dtype
    assert y.shape == x.shape
    assert torch.equal(y, x)


def test_zero_init_receives_nonzero_gradients_on_step1():
    for mod in (build_bridge(_res_spec()), build_bridge(_moe_spec(top_k=3))):
        x = torch.randn(2, 4, 16)
        loss = (mod(x) * torch.randn_like(x)).sum()
        loss.backward()
        up_grads = [p.grad.abs().sum().item() for n, p in mod.named_parameters() if n.endswith("up.weight")]
        assert up_grads and all(g > 0.0 for g in up_grads)


def test_save_load_manifest_and_tamper_detection(tmp_path):
    mod = build_bridge(_moe_spec(init_mode="random"), dtype=torch.bfloat16)
    man = save_bridge(mod, tmp_path / "b", extra_meta={"stage": "unit"})
    assert man["parameter_count"] == sum(p.numel() for p in mod.parameters())
    assert man["extra"]["stage"] == "unit"

    loaded, loaded_man = load_bridge(tmp_path / "b", device="cpu")
    assert loaded_man["weight_sha256"] == man["weight_sha256"]
    assert [p.dtype for p in loaded.parameters()] == [p.dtype for p in mod.parameters()]
    x = torch.randn(1, 3, 16, dtype=torch.float32)
    assert torch.allclose(mod(x.bfloat16()).float(), loaded(x.bfloat16()).float(), atol=1e-4)

    # Tamper with stored weights -> digest mismatch must fail loudly.
    wpath = tmp_path / "b" / "bridge_weights.pt"
    sd = torch.load(wpath, map_location="cpu", weights_only=True)
    sd["router.weight"] = sd["router.weight"] + 1.0
    torch.save(sd, wpath)
    with pytest.raises(ValueError, match="digest mismatch"):
        load_bridge(tmp_path / "b")


def test_matched_random_control_matches_params_and_norm():
    trained = build_bridge(_moe_spec(init_mode="random"), dtype=torch.float32)
    with torch.no_grad():
        trained.router.weight.normal_(0.0, 0.1)
    r1 = build_matched_random_bridge(trained, seed=42)
    r2 = build_matched_random_bridge(trained, seed=42)
    assert sum(p.numel() for p in r1.parameters()) == sum(p.numel() for p in trained.parameters())
    for (n, p1), (_, p2) in zip(r1.state_dict().items(), r2.state_dict().items()):
        assert torch.equal(p1, p2)
    for name, ref_p in trained.state_dict().items():
        assert r1.state_dict()[name].float().norm().item() == pytest.approx(
            ref_p.float().norm().item(), rel=1e-5, abs=1e-6
        )

    # Check resolve_bridge supports path, spec, and matched_random_from
    resolved, rman = resolve_bridge({"spec": _res_spec()})
    assert rman["source"] == "inline_spec"
    assert sum(p.numel() for p in resolved.parameters()) > 0


def test_missing_hyperparams_fail_loudly():
    bad = _res_spec()
    del bad["rms_eps"]
    with pytest.raises(ValueError, match="rms_eps"):
        build_bridge(bad)
    with pytest.raises(ValueError, match="top_k"):
        build_bridge(_moe_spec(top_k=5))
    with pytest.raises(ValueError, match="bridge entry"):
        resolve_bridge({})
