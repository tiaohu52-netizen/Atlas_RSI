"""`foundry:` 是合法模型来源：解析、出处、以及与 `hf:` 相同的装载/声明链。

解析/出处断言只需要 pathlib 与注册表，**不需要** transformers/torch；装载断言才需要。
所以重依赖守卫逐测试下沉，不再放在模块级：模块级 `importorskip` 会让两条纯解析测试
在缺重依赖（或可选 DeepSpeed/CUDA 集成导入失败）的环境里一起被挡死，
于是「适配器位置解析对不对」这件事在任何被阻断的环境里都无从判定。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from atlas_runtime import adapters


def _need_model_stack() -> None:
    """装载链需要 transformers（它自己会拉 torch）；缺就只跳过这一条装载测试。"""
    pytest.importorskip("transformers")


def _make_artifact(root: Path, name: str = "fictional_test") -> Path:
    artifact = root / "artifacts" / name
    artifact.mkdir(parents=True)
    (artifact / "config.json").write_text(
        json.dumps({
            "model_type": "llama",
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "vocab_size": 16,
        }),
        encoding="utf-8",
    )
    (artifact / "tokenizer.json").write_text("{}", encoding="utf-8")
    specs = root / "specs"
    specs.mkdir()
    (specs / ("%s.json" % name)).write_text(
        json.dumps({
            "schema": "atlas.model_spec/1",
            "meta": {
                "id": name,
                "generator_version": "test/1",
                "axes": {"d_model": 8, "layers": 1},
            },
            "architecture": {},
            "weights": {},
            "planted": {"structures": []},
        }),
        encoding="utf-8",
    )
    return artifact


def test_foundry_is_a_first_class_adapter(monkeypatch, tmp_path):
    artifact = _make_artifact(tmp_path)
    monkeypatch.setenv("ATLAS_FOUNDRY_DIR", str(tmp_path / "artifacts"))
    names = {row["name"] for row in adapters.available()}
    assert "foundry" in names
    adapter = adapters.resolve("foundry:fictional_test")
    assert adapter.name == "foundry"
    assert adapter.artifact_path("foundry:fictional_test") == artifact.resolve()


def test_foundry_reports_searched_roots_for_unknown_id(monkeypatch, tmp_path):
    (tmp_path / "artifacts").mkdir()
    monkeypatch.setenv("ATLAS_FOUNDRY_DIR", str(tmp_path / "artifacts"))
    adapter = adapters.resolve("foundry:missing")
    with pytest.raises(FileNotFoundError) as exc:
        adapter.artifact_path("foundry:missing")
    assert "ATLAS_FOUNDRY_DIR" in str(exc.value) or "查过" in str(exc.value)


def test_foundry_artifact_loads_through_the_same_manifest(monkeypatch, tmp_path):
    _need_model_stack()
    from transformers import LlamaConfig, LlamaForCausalLM

    artifact = _make_artifact(tmp_path)
    model = LlamaForCausalLM(LlamaConfig(
        hidden_size=8, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, vocab_size=16,
    ))
    model.save_pretrained(str(artifact))
    monkeypatch.setenv("ATLAS_FOUNDRY_DIR", str(tmp_path / "artifacts"))

    loaded = adapters.load("foundry:fictional_test", device="cpu")
    assert loaded.manifest["fictional"] is True
    assert loaded.manifest["foundry"]["spec_id"] == "fictional_test"
    assert loaded.manifest["foundry"]["spec_digest"]
    assert loaded.manifest["foundry"]["axes"]["d_model"] == 8
    assert loaded.manifest["n_layers"] == 1
    assert loaded.row_source is not None


def _save_llama(artifact: Path, *, norm_kind: str = "rmsnorm", placement: str = "pre",
                layernorm_modules: bool = True) -> None:
    import torch
    import torch.nn as nn
    from transformers import LlamaConfig, LlamaForCausalLM

    artifact.mkdir(parents=True, exist_ok=True)
    config = LlamaConfig(hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=2, vocab_size=16)
    config.norm_kind = norm_kind
    config.norm_placement = placement
    model = LlamaForCausalLM(config)
    if layernorm_modules:
        for layer in model.model.layers:
            layer.input_layernorm = nn.LayerNorm(8)
            layer.post_attention_layernorm = nn.LayerNorm(8)
        model.model.norm = nn.LayerNorm(8)
    with torch.no_grad():
        for index, parameter in enumerate(model.parameters()):
            parameter.add_(0.01 * (index + 1))
    model.save_pretrained(str(artifact))
    (artifact / "tokenizer.json").write_text("{}", encoding="utf-8")


def _write_spec(root: Path, name: str = "fictional_test") -> None:
    specs = root / "specs"
    specs.mkdir(exist_ok=True)
    (specs / ("%s.json" % name)).write_text(
        json.dumps({
            "schema": "atlas.model_spec/1",
            "meta": {"id": name, "generator_version": "test/1",
                     "axes": {"d_model": 8, "layers": 1}},
            "architecture": {}, "weights": {}, "planted": {"structures": []},
        }),
        encoding="utf-8",
    )


def test_layernorm_artifact_loads_as_layernorm_with_bias(monkeypatch, tmp_path):
    _need_model_stack()
    import torch.nn as nn

    artifact = tmp_path / "artifacts" / "fictional_test"
    _save_llama(artifact, norm_kind="layernorm")
    _write_spec(tmp_path)
    monkeypatch.setenv("ATLAS_FOUNDRY_DIR", str(tmp_path / "artifacts"))

    loaded = adapters.load("foundry:fictional_test", device="cpu")
    layer = loaded.model.model.layers[0]
    assert isinstance(layer.input_layernorm, nn.LayerNorm)
    assert isinstance(layer.post_attention_layernorm, nn.LayerNorm)
    assert isinstance(loaded.model.model.norm, nn.LayerNorm)
    assert loaded.manifest["foundry"]["realized_axes"]["norm_kind"] == "layernorm"


def test_declared_layernorm_without_bias_is_refused(monkeypatch, tmp_path):
    _need_model_stack()
    artifact = tmp_path / "artifacts" / "fictional_test"
    _save_llama(artifact, norm_kind="layernorm", layernorm_modules=False)
    _write_spec(tmp_path)
    monkeypatch.setenv("ATLAS_FOUNDRY_DIR", str(tmp_path / "artifacts"))

    with pytest.raises(ValueError, match="缺 bias"):
        adapters.load("foundry:fictional_test", device="cpu")


def test_post_norm_is_bound_per_instance_not_globally(monkeypatch, tmp_path):
    _need_model_stack()
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer

    artifact = tmp_path / "artifacts" / "fictional_test"
    _save_llama(artifact, placement="post")
    _write_spec(tmp_path)
    monkeypatch.setenv("ATLAS_FOUNDRY_DIR", str(tmp_path / "artifacts"))

    loaded = adapters.load("foundry:fictional_test", device="cpu")
    layer = loaded.model.model.layers[0]
    assert "forward" in layer.__dict__, "post 轴必须绑定到实例"
    assert LlamaDecoderLayer.forward.__name__ == "forward", "不得替换类方法"

    pre_artifact = tmp_path / "artifacts" / "fictional_pre"
    _save_llama(pre_artifact, placement="pre")
    _write_spec(tmp_path, "fictional_pre")
    pre = adapters.load("foundry:fictional_pre", device="cpu")
    assert "forward" not in pre.model.model.layers[0].__dict__, "同进程的 pre-norm 不得被污染"
