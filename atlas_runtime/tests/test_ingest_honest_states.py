"""tests/test_ingest_honest_states.py -- 摄取面装不上时的**诚实状态**与**缺失边命名**

背景（契约 §1.2 的本机实测）：装不上的三类都把**第三方异常**当成 Atlas 的状态交出去：

  (a) 只有 config 没有权重的 4-bit 目录 ⇒ 交出裸 ImportError（accelerate），
      目录里没有权重这件事一个字都没提；
  (b) 空目录 ⇒ 用 KeyError 表达「没有适配器认领」，而且只列前缀不给拒绝理由；
  (c) 请求里的 device 被静默丢弃 ⇒ 收据写着别的设备。

本文件钉住修好之后的行为：

  S1 没人认领 ⇒ Atlas 自己的类型（**不是 KeyError**）+ **逐个适配器的拒绝理由**
  S2 工件缺权重 ⇒ missing + missing edge；**先于**任何依赖检查
  S3 第三方 ImportError ⇒ needs_backend + 缺失边命名（不出现裸 ImportError）
  S4 请求里的 device ⇒ 要么被采用、要么被点名拒绝（不被静默丢弃）
  S5 跨容器 model_digest 一致（合成夹具；真实工件走环境变量）
  S6 嵌入模型 roles 如实（没有 LM head ⇒ 明确不可做 next-token 观测）

真实工件（仓库外的模型目录）用环境变量传入，缺了就 skip 并写清条件：

  ATLAS_TEST_W10_MODELS_DIR  —— 一个装着真实模型目录的父目录
"""
from __future__ import annotations

import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
PKG_PARENT = os.path.dirname(RUNTIME)
for _p in (RUNTIME, PKG_PARENT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas_runtime.adapters import registry                      # noqa: E402
from atlas_runtime.adapters.base import (                        # noqa: E402
    DeviceUnsupported, IngestRefusal, MissingInput, NeedsBackend,
    resolve_request_device,
)
from atlas_runtime.adapters.hf_generic import HFGenericAdapter   # noqa: E402

#: 真实工件目录（仓库外 ⇒ 走环境变量，不写本机绝对路径）
MODELS = os.environ.get("ATLAS_TEST_W10_MODELS_DIR", "")


def _hf_dir(folder, quantization=None):
    """一个**只有 config 的 HF 目录**（没有权重文件）。"""
    folder.mkdir(parents=True, exist_ok=True)
    doc = {"model_type": "llama", "architectures": ["LlamaForCausalLM"],
           "hidden_size": 32, "intermediate_size": 64,
           "num_hidden_layers": 1, "num_attention_heads": 4,
           "num_key_value_heads": 2, "vocab_size": 64}
    if quantization is not None:
        doc["quantization_config"] = quantization
    (folder / "config.json").write_text(json.dumps(doc), encoding="utf-8")
    return folder


# ---------------------------------------------------------------- S1 没人认领
def test_no_adapter_claim_is_typed_and_carries_every_refusal(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    res = registry.adapter_for(str(empty))
    assert res.status == registry.NO_ADAPTER
    assert res.claims, "查过的每个适配器都要出现在 claims 里"
    for claim in res.claims:
        assert "refusal" in claim, "每个适配器都要给出**自己的**拒绝理由"
        assert str(claim["refusal"]).strip()
    assert "hf" in {str(c["adapter"]) for c in res.claims}
    # 逐条理由进了 reason（不是只列前缀）
    assert "hf(" in res.reason and "没有模型声明文件" in res.reason


def test_resolve_raises_an_atlas_type_not_keyerror(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(registry.NoAdapterClaims):
        registry.resolve(str(empty))
    try:
        registry.resolve(str(empty))
    except KeyError as exc:                       # pragma: no cover - 回归即失败
        pytest.fail("业务状态被表达成 KeyError: %r" % (exc,))
    except registry.NoAdapterClaims:
        pass


def test_unknown_adapter_name_is_not_a_keyerror():
    with pytest.raises(registry.UnknownAdapter):
        registry.get("no-such-adapter")
    try:
        registry.get("no-such-adapter")
    except KeyError as exc:                       # pragma: no cover - 回归即失败
        pytest.fail("业务状态被表达成 KeyError: %r" % (exc,))
    except registry.UnknownAdapter:
        pass


# ---------------------------------------------------------------- S2 缺权重
def test_missing_weights_are_reported_as_missing_with_an_edge(tmp_path):
    folder = _hf_dir(tmp_path / "cfg-only")
    with pytest.raises(MissingInput) as caught:
        HFGenericAdapter().load(str(folder), device="cpu")
    refusal = caught.value
    assert refusal.status == "missing"
    assert any(edge.edge == "weight-file" for edge in refusal.edges)
    assert "missing edge: weight-file reaches" in str(refusal)
    assert str(folder) in str(refusal)


def test_missing_weights_come_before_any_backend_check(tmp_path):
    """config 声明 4-bit（要 accelerate）但**没有权重** ⇒ 先报缺权重。"""
    folder = _hf_dir(tmp_path / "cfg-only-4bit", {
        "quant_method": "bitsandbytes", "bits": 4,
        "quant_type": "nf4", "double_quant": True})
    with pytest.raises(MissingInput) as caught:
        HFGenericAdapter().load(str(folder), device="cpu")
    refusal = caught.value
    assert refusal.status == "missing"
    assert not [edge for edge in refusal.edges if str(edge.edge).startswith("backend:")]
    assert any(edge.edge == "weight-file" for edge in refusal.edges)


# ---------------------------------------------------------------- S3 第三方异常
def test_third_party_import_error_becomes_needs_backend(tmp_path, monkeypatch):
    import torch
    from safetensors.torch import save_file
    from transformers import PreTrainedModel

    folder = _hf_dir(tmp_path / "hf")
    save_file({"weight": torch.zeros(4)}, str(folder / "model.safetensors"))

    def raiser(*args, **kwargs):
        raise ImportError("Using bitsandbytes 4-bit quantization requires accelerate: "
                          "pip install 'accelerate>=1.1.0'")

    monkeypatch.setattr(PreTrainedModel, "from_pretrained", staticmethod(raiser))
    with pytest.raises(NeedsBackend) as caught:
        HFGenericAdapter().load(str(folder), device="cpu")
    refusal = caught.value
    assert refusal.status == "needs_backend"
    assert any(edge.edge == "backend:accelerate" for edge in refusal.edges)
    assert "accelerate" in str(refusal.detail.get("third_party_message", ""))
    assert not isinstance(refusal, ImportError)


def test_refusals_never_fold_missing_into_false(tmp_path):
    """缺口不许折成 0 / false / 空数组：状态与边都要在。"""
    folder = _hf_dir(tmp_path / "cfg-only")
    with pytest.raises(IngestRefusal) as caught:
        HFGenericAdapter().load(str(folder), device="cpu")
    payload = caught.value.to_dict()
    assert payload["status"] in ("missing", "needs_backend", "undetermined")
    assert payload["missing_edges"]
    assert all(edge["edge"] for edge in payload["missing_edges"])


# ---------------------------------------------------------------- S4 设备
def test_request_device_is_adopted_not_dropped():
    assert resolve_request_device({"device": "cpu"}, "cuda:0") == "cpu"
    assert resolve_request_device({"device": "cuda"}, "cpu") == "cuda"
    assert resolve_request_device({}, "cuda:0") == "cuda:0"
    assert resolve_request_device({"device": "auto"}, "cuda:0") == "cuda:0"
    assert resolve_request_device(None, "cpu") == "cpu"


def test_request_device_that_cannot_run_is_named_not_swapped(monkeypatch):
    # 本机真的没有 CUDA 运行时 ⇒ **点名拒绝**（不静默换成别的设备）。
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", staticmethod(lambda: False))
    with pytest.raises(DeviceUnsupported) as caught:
        resolve_request_device({"device": "cuda"}, "cpu")
    assert caught.value.supported_devices
    assert "cuda" in str(caught.value)


# ---------------------------------------------------------------- S5 digest 一致
def test_model_digest_is_the_same_across_containers(tmp_path):
    """同一个模型：HF 目录 / 裸 safetensors ⇒ 同一个 model_digest。"""
    from transformers import AutoModelForCausalLM, LlamaConfig

    config = LlamaConfig(vocab_size=64, hidden_size=32, num_hidden_layers=1,
                          num_attention_heads=4, num_key_value_heads=2,
                          intermediate_size=64)
    model = AutoModelForCausalLM.from_config(config)
    folder = tmp_path / "hf"
    folder.mkdir()
    model.save_pretrained(str(folder))
    weights = folder / "model.safetensors"
    assert weights.is_file()

    from_dir = registry.load("hf:" + str(folder), device="cpu")
    from_bare = registry.load("raw:" + str(weights), device="cpu")
    assert from_dir.manifest["weight_hash"] == from_bare.manifest["weight_hash"]
    assert from_dir.manifest["weight_hash"]


@pytest.mark.skipif(not MODELS, reason="需要 ATLAS_TEST_W10_MODELS_DIR 指向真实模型目录")
def test_model_digest_is_the_same_across_containers_real():
    folder = os.path.join(MODELS, "Qwen3-Embedding-0.6B")
    weights = os.path.join(folder, "model.safetensors")
    if not os.path.isfile(weights):
        pytest.skip("该目录里没有裸权重文件")
    from_dir = registry.load("hf:" + folder, device="cpu")
    from_bare = registry.load("raw:" + weights, device="cpu")
    assert from_dir.manifest["weight_hash"] == from_bare.manifest["weight_hash"]


# ---------------------------------------------------------------- S6 roles 如实
def test_embedding_model_declares_no_lm_head():
    import transformers
    from atlas_runtime.declaration import declare

    config = transformers.BertConfig(vocab_size=64, hidden_size=32,
                                     num_hidden_layers=1, num_attention_heads=2,
                                     intermediate_size=64)
    manifest = declare(transformers.BertModel(config), name="embed")
    assert manifest["capabilities"]["has_lm_head"] is False
    assert "lm_head" not in manifest["roles"]


def test_causal_model_declares_an_lm_head():
    import transformers
    from atlas_runtime.declaration import declare

    config = transformers.LlamaConfig(vocab_size=64, hidden_size=32,
                                      num_hidden_layers=1, num_attention_heads=4,
                                      num_key_value_heads=2, intermediate_size=64)
    model = transformers.AutoModelForCausalLM.from_config(config)
    manifest = declare(model, name="causal")
    assert manifest["capabilities"]["has_lm_head"] is True
    assert manifest["roles"]["lm_head"]
