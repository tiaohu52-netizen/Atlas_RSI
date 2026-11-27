import importlib

import pytest
import torch

from atlas_runtime import weight_quant_probe as probe


def test_group_probe_import_preserves_the_default_expression():
    original = probe._quantize_
    importlib.import_module("atlas_runtime.quant_g128_probe")
    assert probe._quantize_ is original


@pytest.mark.parametrize("group", [None, 32, 128])
def test_probe_agrees_with_independent_bf16_integer_grid(group):
    row = torch.linspace(-.63, .91, 256)
    row[3] = 8
    source = torch.stack((row, torch.zeros_like(row))).bfloat16()
    width = group or source.shape[1]
    blocks = source.double().reshape(2, -1, width)
    scales = blocks.abs().amax(-1, keepdim=True) / 127
    scales[scales == 0] = 1
    expected = ((blocks / scales).round() * scales).reshape_as(source).bfloat16()
    measured = source.clone()
    assert probe._quantize_(measured, group) == scales.numel()
    assert not torch.equal(expected, source)
    assert torch.equal(measured, expected)


def test_declared_groups_apply_per_module_in_a_joint_trial_and_restore():
    from atlas_runtime.group_quant import deployment_group
    from atlas_runtime.quant_adopt_study import quantized_modules

    assert deployment_group(dict(name="old_g32", format="int8_sym_perout_bf16_dequant")) == 1
    assert deployment_group(dict(name="unseen", format="int8_sym_group7_bf16_dequant")) == 7
    with pytest.raises(ValueError, match="different grids"):
        deployment_group(dict(group=4, format="int8_sym_group7_bf16_dequant"))
    net = torch.nn.Sequential(torch.nn.Linear(28, 28, bias=False), torch.nn.Linear(28, 3, bias=False)).bfloat16()
    original = [m.weight.detach().clone() for m in net]
    x = torch.linspace(-1., 1., 28).reshape(1, 28).bfloat16()
    expected = x
    for weight, width in zip(original, (28, 7)):
        y = weight.float().reshape(len(weight), -1, width)
        s = y.abs().amax(-1, keepdim=True)/127
        expected = expected @ ((y/s).round()*s).reshape_as(weight).bfloat16().T
    with torch.no_grad(), quantized_modules(list(net), group={net[0]: 1, net[1]: 7}):
        assert torch.equal(expected, net(x))
        assert net[0]._atlas_scale.shape == (28,) and net[1]._atlas_scale.shape == (3, 4)
    assert all(torch.equal(m.weight, old) and not hasattr(m, "_atlas_group") for m, old in zip(net, original))


def test_failed_probe_restores_preceding_weight(monkeypatch):
    from types import SimpleNamespace
    from atlas_runtime.model_identity import state_sha256

    net = torch.nn.ModuleList([torch.nn.Linear(28, 3, bias=False), torch.nn.Linear(13, 4, bias=False)]).bfloat16()
    digest = state_sha256(net, 128)
    worker = SimpleNamespace(load=lambda _: SimpleNamespace(model=net), unload=lambda _: None, device="cpu")
    monkeypatch.setattr(probe, "FixedLoopPlans", lambda _: SimpleNamespace(text=None))
    monkeypatch.setattr(probe, "timing_panel", lambda *_: ([dict(id="a", panel="fit", group="x", target_ids=[0, 0])], None))
    monkeypatch.setattr(probe, "cached_replay", lambda *_: (None, torch.zeros(2, 2)))
    protocol = dict(groups=[dict(name="both", tensors=["weight"], format="int8_sym_group7_bf16_dequant")],
                    decode_warmup=0, decode_steps=1, bootstrap_draws=1, bootstrap_seed=0)
    with pytest.raises(ValueError, match="divisible"):
        probe.study(worker, dict(model="local", weight_digest=digest, fingerprint_chunk_bytes=128), [], protocol)
    assert state_sha256(net, 128) == digest


def test_export_cannot_certify_a_mixed_trial_from_an_old_uniform_joint_measurement():
    from atlas_runtime.quant_export import export

    groups = [dict(name="row", modules=["first"], group=1), dict(name="small", modules=["second"], group=7)]
    old = dict(action="quant_adopt", baseline=dict(digest="parent"), protocol=dict(groups=groups),
               selection=dict(accepted=["row", "small"]), evidence=dict(groups=[], joint=dict(accepted=True)))
    with pytest.raises(ValueError, match="accepted joint measurement"):
        export(None, dict(weight_digest="parent"), dict(groups=groups), old)


def test_mixed_grid_export_reloads_and_rejects_wrong_scale_layout_atomically(tmp_path):
    from copy import deepcopy
    from types import SimpleNamespace
    from safetensors.torch import load_file, save_file
    from atlas_runtime.loop_quant_mount import mount_from_declaration
    from atlas_runtime.model_identity import state_sha256
    from atlas_runtime.quant_export import export

    net = torch.nn.Sequential(torch.nn.Linear(28, 28, bias=False), torch.nn.Linear(28, 3, bias=False)).bfloat16()
    source, dest = tmp_path/"parent", tmp_path/"mixed"
    source.mkdir()
    save_file(net.state_dict(), str(source/"model.safetensors"))
    digest = state_sha256(net, 512)
    groups, measured = [], []
    for i, width in enumerate((1, 7)):
        w = net[i].weight
        groups.append(dict(name=str(i), modules=[str(i)], group=width))
        scales = w.shape[0] * (1 if width == 1 else w.shape[1]//width)
        measured.append(dict(name=str(i), group=width, modules=1, parameters=[f"{i}.weight"],
                             declared_bytes=w.numel() - 4*scales))
    adopt = dict(action="quant_adopt", baseline=dict(digest=digest), protocol=dict(groups=groups),
                 selection=dict(accepted=["0", "1"]), evidence=dict(groups=measured,
                 joint=dict(accepted=True, groups={"0": 1, "1": 7})))
    result = export(None, dict(model=str(source), weight_digest=digest), dict(groups=groups, destination=str(dest)), adopt)
    declaration = result["evidence"]["declaration"]
    assert declaration["implementation"] == "w8a16_grouped_bf16_dequant"
    good = deepcopy(net)
    receipt = mount_from_declaration(SimpleNamespace(model=good), declaration, dest, "cpu")
    assert receipt["status"] == "active" and [m._atlas_group for m in good] == [1, 7]
    file = dest/"atlas-quant.safetensors"
    data = load_file(str(file))
    key = declaration["tensors"][1]["s"]
    data[key] = data[key].reshape(-1)
    save_file(data, str(file))
    failed = mount_from_declaration(SimpleNamespace(model=net), declaration, dest, "cpu")
    assert failed["status"] == "skipped" and "scale shape" in failed["reason"]
    assert all(not hasattr(m, "_atlas_group") and "forward" not in vars(m) for m in net)
    assert state_sha256(net, 512) == digest
