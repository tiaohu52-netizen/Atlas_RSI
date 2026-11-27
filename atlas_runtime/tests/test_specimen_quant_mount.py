import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from atlas_runtime import adapters
from atlas_runtime.loop_quant_mount import mount_from_declaration
from atlas_runtime.model_identity import state_sha256
from atlas_runtime.quant_adopt_study import quantized_modules
from atlas_runtime.quant_export import export
from examples.specimen_quant_mount import inspect_case, write_sidecar


@pytest.mark.parametrize("width,depth,seed", [(8, 2, 923), (13, 3, 61)])
def test_rejection_preserves_every_weight_and_output(tmp_path, width, depth, seed):
    for damage in [None, *range(depth)]:
        result = inspect_case(tmp_path, width, depth, seed, "cpu", damage)
        assert result["consistent"], result


def test_trial_failure_restores_trainability_and_state(tmp_path):
    net = torch.nn.Sequential(torch.nn.Linear(7, 8).bfloat16(), torch.nn.Linear(8, 3))
    original = state_sha256(net, 64)
    with pytest.raises(NotImplementedError), quantized_modules(list(net)):
        pytest.fail("mixed dtypes should reject the trial")
    assert state_sha256(net, 64) == original
    assert net[0].weight.requires_grad and "forward" not in vars(net[0])


def test_shared_storage_and_duplicate_declarations_are_atomic(tmp_path):
    net = torch.nn.Sequential(torch.nn.Linear(8, 8, bias=False), torch.nn.Linear(8, 8, bias=False)).bfloat16()
    net[1].weight = net[0].weight
    before = state_sha256(net, 64)
    decl, _ = write_sidecar(tmp_path, list(net.named_parameters()), before)
    receipt = mount_from_declaration(SimpleNamespace(model=net), decl, tmp_path, "cpu")
    assert receipt["status"] == "skipped" and "shared" in receipt["reason"]
    assert net[0].weight is net[1].weight and state_sha256(net, 64) == before
    net[1].weight = torch.nn.Parameter(net[0].weight.detach().clone())
    before = state_sha256(net, 64)
    decl, _ = write_sidecar(tmp_path, list(net.named_parameters()), before)
    decl["tensors"].append(decl["tensors"][1])
    receipt = mount_from_declaration(SimpleNamespace(model=net), decl, tmp_path, "cpu")
    assert receipt["status"] == "skipped" and state_sha256(net, 64) == before


def test_commit_failure_unwinds_buffers_and_forward(tmp_path, monkeypatch):
    net = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2)).bfloat16()
    before = state_sha256(net, 64)
    weights = [(f"{i}.weight", m.weight) for i, m in enumerate(net)]
    decl, _ = write_sidecar(tmp_path, weights, before)
    register = net[1].register_buffer

    def interrupt(name, tensor):
        if name == "_atlas_scale":
            raise RuntimeError("interrupted while registering the second layer")
        register(name, tensor)

    monkeypatch.setattr(net[1], "register_buffer", interrupt)
    out = mount_from_declaration(SimpleNamespace(model=net), decl, tmp_path, "cpu")
    assert out["status"] == "skipped" and "interrupted" in out["reason"]
    assert state_sha256(net, 64) == before
    assert all("forward" not in vars(m) and m.weight is w for m, (_, w) in zip(net, weights))


def test_export_and_normal_hf_load_use_the_measured_modules(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    source = tmp_path / "source"
    dest = tmp_path / "export"
    torch.manual_seed(53)
    config = LlamaConfig(vocab_size=40, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=2, tie_word_embeddings=False)
    LlamaForCausalLM(config).bfloat16().save_pretrained(source)
    parent = adapters.load(f"hf:{source}", device="cpu", dtype=torch.bfloat16)
    digest = state_sha256(parent.model, 512)
    patterns = ["self_attn.q_proj", "self_attn.k_proj."]
    group = {"name": "mixed patterns", "modules": patterns}
    names = [name + ".weight" for name, m in parent.model.named_modules()
             if any(pattern in name for pattern in patterns)]
    assert len(names) == 1
    weight = parent.model.get_parameter(names[0])
    group_obs = dict(name=group["name"], parameters=names, modules=1, declared_bytes=weight.numel()-4*weight.shape[0])
    adopt = dict(action="quant_adopt", baseline=dict(digest=digest), protocol={"groups": [group]},
                 selection=dict(accepted=[group["name"]]), evidence={"groups": [group_obs]})
    study = dict(model=f"hf:{source}", weight_digest=digest)
    protocol = dict(groups=[group], destination=str(dest))
    report = export(None, study, protocol, adopt)
    assert report["selection"]["sidecar_verified"] and report["resources"]["decoder_forwards"] == 0
    declaration = json.loads((dest / ".atlas-quantization.json").read_bytes())
    assert [e["parameter"] for e in declaration["tensors"]] == names
    mixed = adapters.load(f"hf:{dest}", device="cpu")
    assert mixed.meta["quantization"]["status"] == "active"
    assert mixed.meta["quantization"]["source_weight_digest"] == digest
    reference = parent.model
    rw = reference.get_parameter(names[0])
    _, expected = write_sidecar(tmp_path, [(names[0], rw)], digest)
    ids = torch.tensor([[1, 7, 2]])
    with torch.no_grad():
        original = reference(ids).logits.clone()
        rw.copy_(expected[names[0]])
        assert torch.equal(reference(ids).logits, mixed.model(ids).logits)
    quantized_state = state_sha256(mixed.model, 512)
    q = mixed.model.get_submodule(names[0].rpartition(".")[0])._atlas_wq
    q[0, 0] = 0 if q[0, 0] != 0 else 1
    assert state_sha256(mixed.model, 512) != quantized_state
    file = dest / "atlas-quant.safetensors"
    payload = {k: v.clone() for k, v in load_file(file).items()}
    q = payload[declaration["tensors"][0]["q"]]
    q[0, 0] = 0 if q[0, 0] != 0 else 1
    save_file(payload, str(file))
    rejected = adapters.load(f"hf:{dest}", device="cpu")
    assert rejected.meta["quantization"]["status"] == "skipped"
    assert state_sha256(rejected.model, 512) == digest
    with torch.no_grad():
        assert torch.equal(original, rejected.model(ids).logits)
    group_obs["parameters"] = ["an unmeasured module"]
    with pytest.raises(ValueError, match="measured module set"):
        export(None, study, dict(protocol, destination=str(tmp_path / "wrong")), adopt)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_fused_and_fallback_shapes(tmp_path):
    device = "cuda"
    torch.manual_seed(61)
    for width, batch, bias in [(512, 1, False), (512, 2, False), (13, 1, False), (512, 1, True)]:
        module = torch.nn.Linear(width, 7, bias=bias).to(device=device, dtype=torch.bfloat16)
        parent = state_sha256(module, 512)
        declaration, reference = write_sidecar(tmp_path, [("weight", module.weight)], parent)
        receipt = mount_from_declaration(SimpleNamespace(model=module), declaration, tmp_path, device)
        assert receipt["status"] == "active", receipt
        with torch.no_grad():
            x = torch.randn(batch, 1, width, device=device, dtype=torch.bfloat16)
            expected = torch.nn.functional.linear(x, reference["weight"].cuda(), module.bias)
            torch.testing.assert_close(module(x), expected, atol=.008, rtol=.008)


def test_separate_deployment_arms_preserve_observation_scope():
    from copy import deepcopy
    from atlas_runtime.quant_deploy_study import compare

    protocol = dict(bootstrap_seed=31, bootstrap_draws=40, confidence=.9,
                    bound=dict(max_mean_nll_delta=.01, max_case_nll_delta=.02))
    row = dict(id="window", group="text", panel="audit", nll_nats=1., logits_sha256="a" * 64,
               decode_seconds=[1.], prefill_seconds=.1)
    ref = dict(action="quant_deploy_arm", model="parent", arm="bf16", protocol=protocol,
               baseline=dict(digest="original"), provenance=dict(manifest_sha256="test", device="test",
               capability=[], torch_version="test"), resources=dict(decoder_forwards=2),
               evidence=dict(rows=[row], resident_bytes=1000, quantization=None, operators={}))
    mixed = deepcopy(ref)
    mixed.update(arm="mixed", model="child", baseline=dict(digest="modified"))
    mixed["evidence"].update(quantization=dict(status="active", source_weight_digest="original"), resident_bytes=700)
    mixed["evidence"]["rows"][0].update(nll_nats=1.1, logits_sha256="b" * 64)
    result = compare(protocol, mixed, ref)
    assert result["selection"]["accepted"] is False
    assert result["evidence"]["deployment"]["realized_freed_bytes"] == 300
    assert "max_logit_abs_delta" not in result["evidence"]
    mixed["evidence"]["rows"].append(row)
    with pytest.raises(ValueError, match="distinct"):
        compare(protocol, mixed, ref)
    mixed["evidence"]["rows"].pop()
    mixed["evidence"]["quantization"]["source_weight_digest"] = "another parent"
    with pytest.raises(ValueError, match="parent"):
        compare(protocol, mixed, ref)
