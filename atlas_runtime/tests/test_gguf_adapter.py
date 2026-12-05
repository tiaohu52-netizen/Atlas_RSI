"""atlas_runtime.adapters.gguf -- GGUF 适配器的执行契约。

三件事：

  1. **能执行**：规范合法的 GGUF ⇒ 装载出一个真能前向的因果模块，清单里的
     execution/capabilities 如实反映「可执行」。
  2. **不把非法载荷说成可执行**：树内夹具已是 ggml 标准块布局 ⇒ 装得出来、跑得动；
     但**块尾缩放**的旧约定载荷仍要结构化拒绝（needs_backend + 缺哪条事实），
     不是「跑出一个假读数」。
  3. **设备声明是真的**：只声明 cpu（量化读取必须留在 CPU）。
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

from atlas_runtime import adapters, gguf_quant
from atlas_runtime.gguf_module import GGUFUnsupported
from atlas_runtime.weights_families import build_fixture

try:
    from test_gguf_module import build_reference_llama, export_llama_gguf
except ImportError:                       # 直接以文件方式运行时
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_gguf_module import build_reference_llama, export_llama_gguf


def test_gguf_adapter_executes_a_canonical_llama(tmp_path):
    reference = build_reference_llama()
    path = export_llama_gguf(str(tmp_path / "canonical_llama.gguf"), reference)
    loaded = adapters.load("gguf:" + path, device="cpu")
    try:
        assert loaded.meta["adapter"] == "gguf"
        manifest = loaded.manifest
        assert manifest["execution"]["status"] == "ready"
        assert manifest["execution"]["device"] == "cpu"
        assert manifest["capabilities"]["execution"] is True
        assert manifest["capabilities"]["parameter_surface"] is True
        assert manifest["artifact"]["architecture"] == "llama"
        assert manifest["artifact"]["tensor_count"] > 0
        # 模块树能被声明读出角色（探针与观测靠它，不靠名字）
        assert manifest["roles"]["attention-like"]
        assert manifest["roles"]["mlp-like"]
        assert manifest["roles"]["embed-like"] == ["embed_tokens"]
        assert manifest["roles"]["lm_head"] == ["lm_head"]
        # 真能前向：逐位置 logits
        ids = torch.tensor([[1, 7, 13]])
        with torch.no_grad():
            logits = loaded.model(ids).logits
        assert tuple(logits.shape) == (1, 3, 97)
        assert torch.isfinite(logits).all()
        # 参数是真 Parameter（参数编辑作用于它们）
        params = dict(loaded.model.named_parameters())
        assert params
        assert all(isinstance(value, torch.nn.Parameter) for value in params.values())
    finally:
        loaded.close()


def test_gguf_adapter_declares_only_cpu():
    from atlas_runtime.adapters.gguf import GGUFAdapter

    assert GGUFAdapter.supported_devices == ("cpu",)
    assert GGUFAdapter().declared_devices() == ("cpu",)


def test_gguf_in_tree_fixture_is_legal_and_executes():
    """树内夹具是**合法 GGUF**（标准块布局）⇒ 装得出来、跑得动，不是假读数。"""
    fixture = build_fixture("dense_llama")
    loaded = adapters.load("gguf:" + fixture["path"], device="cpu")
    try:
        manifest = loaded.manifest
        assert manifest["execution"]["status"] == "ready"
        assert manifest["artifact"]["architecture"] == "llama"
        assert manifest["roles"]["attention-like"]
        assert manifest["roles"]["mlp-like"]
        ids = torch.tensor([[1, 7, 13]])
        with torch.no_grad():
            logits = loaded.model(ids).logits
        assert tuple(logits.shape) == (1, 3, 128)
        assert torch.isfinite(logits).all()
    finally:
        loaded.close()


def _legacy_block_layout_copy(source, target):
    """把合法夹具的量化载荷改成**块尾缩放**的旧约定（码段在前、缩放因子在后）。"""
    with open(source, "rb") as handle:
        blob = bytearray(handle.read())
    meta, tensors, data_start = gguf_quant.read_index(source)
    for name in sorted(tensors):
        kind, dims, offset = tensors[name]
        entry = gguf_quant.lookup(int(kind))
        if "element_struct" in entry:
            continue
        segments = {str(seg["role"]): (int(seg["offset"]), int(seg["bytes"]))
                    for seg in entry["segments"]}
        scale_off, scale_width = segments["scale"]
        codes_off, codes_width = segments["codes"]
        width = int(entry["block_bytes"])
        count = 1
        for dim in dims:
            count *= int(dim)
        base = data_start + int(offset)
        for index in range(count // int(entry["block_elements"])):
            start = base + index * width
            chunk = bytes(blob[start:start + width])
            blob[start:start + width] = (chunk[codes_off:codes_off + codes_width]
                                         + chunk[scale_off:scale_off + scale_width])
    with open(target, "wb") as handle:
        handle.write(bytes(blob))
    return target


def test_gguf_legacy_block_layout_payload_is_refused_with_the_standard_layout_reason(tmp_path):
    """**块尾缩放**的旧约定载荷 ⇒ 结构化拒绝，不给假读数。"""
    fixture = build_fixture("dense_llama")
    path = _legacy_block_layout_copy(fixture["path"], str(tmp_path / "legacy_layout.gguf"))
    with pytest.raises(GGUFUnsupported) as excinfo:
        adapters.load("gguf:" + path, device="cpu")
    message = str(excinfo.value)
    assert message.startswith("needs_backend:")
    assert excinfo.value.missing
    facts = " ".join(str(item.get("fact")) for item in excinfo.value.missing)
    assert "载荷" in facts, facts
    reasons = " ".join(str(item.get("reason")) for item in excinfo.value.missing)
    assert "ggml 标准块布局" in reasons, reasons


def test_gguf_bare_path_is_claimed_by_container_header():
    fixture = build_fixture("dense_llama")
    resolution = adapters.adapter_for(fixture["path"])
    assert resolution.resolved
    assert resolution.adapter.name == "gguf"
    assert resolution.scheme == ""
    assert resolution.location == fixture["path"]


def test_gguf_rejects_non_cpu_execution_explicitly():
    fixture = build_fixture("dense_llama")
    with pytest.raises(ValueError, match="CPU"):
        adapters.load("gguf:" + fixture["path"], device="cuda")
