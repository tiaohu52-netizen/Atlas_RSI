from pathlib import Path

import math

import pytest
import torch

from atlas_runtime import adapters
from atlas_runtime.weights_families import build_fixture


def test_gguf_fixture_enters_loaded_parameter_surface():
    fixture = build_fixture("dense_llama")
    spec = "gguf:" + fixture["path"]
    loaded = adapters.load(spec, device="cpu")
    try:
        assert loaded.meta["adapter"] == "gguf"
        # 通用 GGUF 适配器只承诺参数面与 tensor 读取；logits 执行明确为 not_ready。
        assert loaded.manifest["execution"]["status"] == "not_ready"
        assert loaded.manifest["capabilities"]["parameter_surface"] is True
        assert loaded.manifest["capabilities"]["execution"] is False
        assert loaded.manifest["execution"]["tensor_count"] > 0
        first = loaded.model.tensor(loaded.model.tensor_names[0])
        assert isinstance(first, torch.Tensor)
        assert first.numel() > 0
        result = loaded.model(tensors=[loaded.model.tensor_names[0]])
        # 范数是 L2：由 Rust 公式求值返回一个数（PY-1 交出之后 Python 不再自己算），
        # 所以它不再是张量——`.item()` 那代断言属于 `9209550` 之前的形状。
        norm = result["parameter_norm"]
        assert isinstance(norm, float) and math.isfinite(norm) and norm > 0
        reference = loaded.model.tensor(loaded.model.tensor_names[0]).reshape(-1)
        expected = float(torch.linalg.vector_norm(reference.double(), 2))
        assert abs(norm - expected) <= 1e-12 * max(1.0, abs(expected)), \
            "IR 求值的范数必须与独立参照（torch f64 向量范数）一致；实测两者逐位相同"
        assert result["tensors"] == [loaded.model.tensor_names[0]]
    finally:
        loaded.close()


def test_gguf_parameter_norm_is_delegated_to_ir_formula(monkeypatch):
    fixture = build_fixture("dense_llama")
    loaded = adapters.load("gguf:" + fixture["path"], device="cpu")
    calls = []

    def evaluate(formula, args):
        calls.append((formula, args))
        return 7.0

    monkeypatch.setattr("atlas_runtime.ir_eval.evaluate", evaluate)
    try:
        names = list(loaded.model.tensor_names[:2])
        loaded.model(tensors=names)
        assert len(calls) == 1
        formula, args = calls[0]
        assert formula == "slice_norm"
        assert len(args) == 1 and args[0][0] == "x" and args[0][2] == "scalar"
        assert len(args[0][1]) == sum(loaded.model.tensor(name).numel() for name in names)
    finally:
        loaded.close()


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
