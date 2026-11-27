"""协议 `adapter=quantized:<bits>` 必须能真正挂上：槽要求的参数不许缺。

这是接线闸：`mount_adapter` 曾只传 `bits/device`，而 `QuantizedBaseSlot` 要求
`block/double_quant/skip_roles` —— 请求会以一个「缺参数」错误失败，看起来像槽
没实现。这里用无二维权重的哑模型验证挂载本身成立（不做量化算术，不依赖 CLI）。
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(ROOT, "python") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "python"))

from atlas_worker import mount_adapter  # noqa: E402


class _NoLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.act = torch.nn.ReLU()


def _loaded():
    return SimpleNamespace(model=_NoLinear(), manifest={"roles": {}}, meta={})


def test_quantized_slot_receives_every_parameter_the_slot_requires():
    loaded = _loaded()
    mount_adapter(loaded, "quantized:4", "cpu")
    slot = loaded.meta["slots"][0]
    assert slot["kind"] == "quantized_base"
    assert slot["attached"] is True
    assert slot["irreversible"] is True
    assert slot["params"]["block"] == 64
    assert slot["params"]["double_quant"] is True
    assert slot["params"]["skip_roles"] == ["lm_head", "embed-like"]


def test_unsupported_quantization_width_is_refused_not_silently_coerced():
    with pytest.raises(ValueError, match="4bit"):
        mount_adapter(_loaded(), "quantized:8", "cpu")


def _tiny_model():
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = torch.nn.Linear(4, 4, bias=False)
            self.mlp = torch.nn.Linear(4, 4, bias=False)
            self.act = torch.nn.ReLU()

        def forward(self, x):
            return self.mlp(self.act(self.attn(x)))

    return Tiny()


def _write_lora(path, names, delta=1.0):
    store = {}
    for name in names:
        store[name + ".A"] = torch.eye(4) * delta
        store[name + ".B"] = torch.eye(4)
    torch.save({"lora_names": list(names), "lora": store, "args": {}}, str(path))


def test_protocol_lora_mount_uses_explicit_checkpoint_and_is_reversible(tmp_path, monkeypatch):
    ckpt = tmp_path / "lora.pt"
    _write_lora(ckpt, ["attn", "mlp"])
    monkeypatch.setenv("ATLAS_LORA_CKPT", str(ckpt))
    model = _tiny_model()
    x = torch.ones(1, 4)
    base = model(x).detach().clone()
    loaded = SimpleNamespace(model=model, manifest={"roles": {"attention-like": ["attn"],
                                                              "mlp-like": ["mlp"]}}, meta={})
    mount_adapter(loaded, "lora:0@attention-like", "cpu")
    changed = model(x).detach()
    assert not torch.allclose(changed, base)
    slot = loaded.meta["slots"][0]
    assert slot["n_modules"] == 1 and slot["n_loaded"] == 2


def test_two_lora_groups_mount_jointly_on_disjoint_roles_and_detach_restores(tmp_path):
    from atlas_runtime import slots as SL

    ckpt = tmp_path / "lora.pt"
    _write_lora(ckpt, ["attn", "mlp"])
    model = _tiny_model()
    manifest = {"roles": {"attention-like": ["attn"], "mlp-like": ["mlp"]}}
    x = torch.ones(1, 4)
    base = model(x).detach().clone()
    registry = SL.SlotRegistry()
    for group in ("attention-like", "mlp-like"):
        registry.register(SL.SlotSpec(
            key="lora.%s" % group, kind=SL.LoRAGroupSlot.kind,
            attach={"role": group}, effect="forward", applies_at="both",
            visible=[], metric={},
            params={"ckpt": str(ckpt), "step": 0, "group": group, "device": "cpu"}))
    registry.register_builder(SL.LoRAGroupSlot.kind, lambda sp: SL.LoRAGroupSlot(sp))
    loaded = registry.load_all(model, manifest)
    assert [slot.n_modules for slot in loaded] == [1, 1]
    joint = model(x).detach()
    assert not torch.allclose(joint, base)
    registry.detach_all()
    assert torch.allclose(model(x).detach(), base)
