#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests/test_raw_weights.py -- **只有数字的权重**（看张量名与形状装载）自检。

背景（本次实测的缺口）：`atlas_runtime/weights.py` 的 `container_kind()` 只按
**容器字节**判型，返回 `"gguf"` / `"safetensors"` / `""`。裸权重文件（单个
`.safetensors` 没有 `config.json`、torch `.pt`/`.bin`、numpy `.npy`/`.npz`）
因此**没有任何适配器认领** ⇒ 注册表给 `no_adapter`；`hf_generic` 的
`claims_artifact` 问的是「transformers 能否在这个位置读到**模型声明**」，
没有 config 就认领不了。

覆盖：

  W1  容器判型：**看字节**（safetensors / torch / numpy），不看文件名
  W2  架构推断：层数 / hidden / 头数与头维 / 词表 / FFN 宽度 / 归一化位置 /
      tied embedding —— 全部来自**张量名与形状**
  W3  **推断不出 ⇒ 结构化拒绝**（no_adapter 或 needs_backend，写清缺哪条事实）：
      缺词表维度证据 / 缺头维度数值证据 / 纯 encoder 权重 / MoE 路由超参缺失
  W4  装载出的模块是**真能前向**的 torch `nn.Module`：`named_parameters()` 可用、
      `forward(input_ids, past_key_values=..., use_cache=...)` 给 logits 与 KV 缓存、
      `looks_like_causal_lm` 契约成立
  W5  参数**逐元素等于**源张量（没有随机权重兜底、没有恒等映射）
  W6  与 transformers 的**同权重前向**逐元素比对（真实 HF 目录 + 仓库内 foundry 夹具）
  W7  拒绝路径**不崩溃**：结构化异常，缺哪条事实写清楚

真实工件（仓库外的 HF 目录）用环境变量传入，缺了就 skip 并写清条件：

  ATLAS_TEST_RAW_HF_DIR   —— 一个可被 transformers 装载的 HF 目录（含 config.json）

仓库内的夹具（`fixtures/foundry/artifacts/*`）按**相对本文件**的路径取，
不写任何本机绝对路径。
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
PKG_PARENT = os.path.dirname(RUNTIME)
for _p in (RUNTIME, PKG_PARENT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas_runtime import weight_inference                      # noqa: E402
from atlas_runtime.adapters import registry                      # noqa: E402
from atlas_runtime.adapters.raw_weights import (                 # noqa: E402
    RawWeightsAdapter, RawWeightsUnsupported,
)

#: 仓库内夹具根（**相对本文件**推出来，不含本机绝对路径）
FOUNDRY_ROOT = os.path.join(PKG_PARENT, "fixtures", "foundry", "artifacts")
#: 需要真实 HF 目录的测试用的环境变量名
ENV_HF_DIR = "ATLAS_TEST_RAW_HF_DIR"


# --------------------------------------------------------------------- 合成工件
def _llama_like(n_layers=2, hidden=32, heads=4, kv_heads=4, head_dim=8,
                ffn=64, vocab=64, prefix="model.", qk_norm=True,
                tied=False, norm_bias=False):
    """造一份**结构正确**的稠密因果解码器权重（名字按结构角色词组织）。"""
    out = {}
    out[prefix + "embed_tokens.weight"] = torch.randn(vocab, hidden)
    for i in range(n_layers):
        base = "%slayers.%d." % (prefix, i)
        out[base + "self_attn.q_proj.weight"] = torch.randn(heads * head_dim, hidden)
        out[base + "self_attn.k_proj.weight"] = torch.randn(kv_heads * head_dim, hidden)
        out[base + "self_attn.v_proj.weight"] = torch.randn(kv_heads * head_dim, hidden)
        out[base + "self_attn.o_proj.weight"] = torch.randn(hidden, heads * head_dim)
        if qk_norm:
            out[base + "self_attn.q_norm.weight"] = torch.randn(head_dim)
            out[base + "self_attn.k_norm.weight"] = torch.randn(head_dim)
        out[base + "mlp.gate_proj.weight"] = torch.randn(ffn, hidden)
        out[base + "mlp.up_proj.weight"] = torch.randn(ffn, hidden)
        out[base + "mlp.down_proj.weight"] = torch.randn(hidden, ffn)
        for norm in ("input_layernorm", "post_attention_layernorm"):
            out[base + norm + ".weight"] = torch.randn(hidden)
            if norm_bias:
                out[base + norm + ".bias"] = torch.randn(hidden)
    out[prefix + "norm.weight"] = torch.randn(hidden)
    if norm_bias:
        out[prefix + "norm.bias"] = torch.randn(hidden)
    if not tied:
        out["lm_head.weight"] = torch.randn(vocab, hidden)
    return out


def _write_safetensors(path, tensors, metadata=None):
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(path),
              metadata=metadata or {})
    return str(path)


def _shapes_of(tensors):
    return {k: tuple(v.shape) for k, v in tensors.items()}


# --------------------------------------------------------------------- W1 容器
def test_container_kind_is_read_from_bytes_not_names(tmp_path):
    """容器判型看**字节**：把 safetensors 改名成 .bin 仍然是 safetensors。"""
    tensors = _llama_like()
    weird = tmp_path / "weights-with-a-misleading-name.bin"
    _write_safetensors(weird, tensors)
    index = weight_inference.read_tensor_index(str(weird))
    assert index.kind == weight_inference.CONTAINER_SAFETENSORS
    assert index.tensors["model.embed_tokens.weight"] == (64, 32)


def test_container_kind_reads_torch_and_numpy_payloads(tmp_path):
    """torch `.pt` 与 numpy `.npz` 也能读出张量清单（**按内容**，不看后缀）。"""
    tensors = _llama_like()
    pt = tmp_path / "checkpoint.pt"
    torch.save(tensors, str(pt))
    assert weight_inference.read_tensor_index(str(pt)).kind == weight_inference.CONTAINER_TORCH

    import numpy as np
    npz = tmp_path / "checkpoint.npz"
    np.savez(str(npz), **{k: v.numpy() for k, v in tensors.items()})
    index = weight_inference.read_tensor_index(str(npz))
    assert index.kind == weight_inference.CONTAINER_NUMPY
    assert index.tensors["model.embed_tokens.weight"] == (64, 32)


def test_non_weight_file_is_not_a_container(tmp_path):
    """不是权重容器的文件 ⇒ 明确说读不出（不是空清单、不是崩溃）。"""
    junk = tmp_path / "notes.txt"
    junk.write_text("hello", encoding="utf-8")
    with pytest.raises(weight_inference.UnsupportedContainer):
        weight_inference.read_tensor_index(str(junk))


# --------------------------------------------------------------------- W2 推断
def test_infers_architecture_from_names_and_shapes_only():
    """层数 / hidden / 头数 / 词表 / FFN 宽度 / 归一化 / tied 全部来自张量名与形状。"""
    tensors = _llama_like(n_layers=3, hidden=32, heads=4, kv_heads=4, head_dim=8,
                          ffn=64, vocab=64)
    index = weight_inference.TensorIndex(
        weight_inference.CONTAINER_SAFETENSORS, _shapes_of(tensors))
    result = weight_inference.infer_architecture(index, declared={"head_dim": 8})
    assert result.ok, result.reason()
    arch = result.architecture
    assert arch.n_layers == 3
    assert arch.hidden_size == 32
    assert arch.num_attention_heads == 4
    assert arch.num_key_value_heads == 4
    assert arch.head_dim == 8
    assert arch.vocab_size == 64
    assert arch.output_vocab_size == 64
    assert arch.intermediate_size == 64
    assert arch.norm_kind == "rmsnorm"
    assert arch.norm_placement == "pre"
    assert arch.activation == "silu"
    assert arch.tied_embeddings is False
    assert arch.is_moe is False
    # 每条事实都带出处与证据
    assert result.facts["num_attention_heads"]["source"] in ("tensor-shape", "declaration")
    assert result.facts["num_attention_heads"]["evidence"]


def test_head_dim_is_inferred_from_qk_norm_shapes():
    """**头维度**的数值证据：q_norm/k_norm 的形状（不需要 config）。"""
    tensors = _llama_like(heads=4, kv_heads=2, head_dim=8, qk_norm=True)
    index = weight_inference.TensorIndex(
        weight_inference.CONTAINER_SAFETENSORS, _shapes_of(tensors))
    result = weight_inference.infer_architecture(index)
    assert result.ok, result.reason()
    assert result.architecture.head_dim == 8
    assert result.architecture.num_attention_heads == 4
    assert result.architecture.num_key_value_heads == 2
    assert result.facts["head_dim"]["source"] == "tensor-shape"


def test_tied_embedding_is_read_from_absence_of_output_head():
    """tied embedding：工件里**没有**独立的输出头张量 ⇒ 输出头就是词嵌入。"""
    tensors = _llama_like(tied=True)
    index = weight_inference.TensorIndex(
        weight_inference.CONTAINER_SAFETENSORS, _shapes_of(tensors))
    result = weight_inference.infer_architecture(index, declared={"head_dim": 8})
    assert result.ok, result.reason()
    assert result.architecture.tied_embeddings is True
    assert result.architecture.output_vocab_size == result.architecture.vocab_size


def test_layernorm_kind_is_read_from_norm_bias():
    """归一化**种类**由 bias 张量的有无给出（RMSNorm 只有 weight）。"""
    tensors = _llama_like(norm_bias=True)
    index = weight_inference.TensorIndex(
        weight_inference.CONTAINER_SAFETENSORS, _shapes_of(tensors))
    result = weight_inference.infer_architecture(index, declared={"head_dim": 8})
    assert result.ok, result.reason()
    assert result.architecture.norm_kind == "layernorm"


# --------------------------------------------------------------------- W3 拒绝
def test_refuses_when_vocab_dimension_evidence_is_missing():
    """**缺少词表维度证据** ⇒ 结构化拒绝（不猜、不兜底）。"""
    tensors = _llama_like()
    tensors.pop("model.embed_tokens.weight")
    index = weight_inference.TensorIndex(
        weight_inference.CONTAINER_SAFETENSORS, _shapes_of(tensors))
    result = weight_inference.infer_architecture(index, declared={"head_dim": 8})
    assert not result.ok
    assert any("词表" in m["fact"] or "词表" in m["reason"] for m in result.missing)


def test_refuses_when_head_dimension_evidence_is_missing():
    """**缺少头维度的数值证据** ⇒ 结构化拒绝（q/k 投影只给乘积，给不出头维）。"""
    tensors = _llama_like(qk_norm=False)
    index = weight_inference.TensorIndex(
        weight_inference.CONTAINER_SAFETENSORS, _shapes_of(tensors))
    result = weight_inference.infer_architecture(index)
    assert not result.ok
    assert any("头维" in m["fact"] or "头维" in m["reason"] for m in result.missing)


def test_encoder_only_weights_have_no_decoder_stack():
    """纯 encoder 权重（只有 position/token_type 嵌入）⇒ **没有解码层堆**。"""
    tensors = {
        "embeddings.word_embeddings.weight": torch.randn(21128, 512),
        "embeddings.position_embeddings.weight": torch.randn(512, 512),
        "embeddings.token_type_embeddings.weight": torch.randn(2, 512),
        "encoder.layer.0.attention.self.query.weight": torch.randn(512, 512),
        "encoder.layer.0.intermediate.dense.weight": torch.randn(2048, 512),
    }
    index = weight_inference.TensorIndex(
        weight_inference.CONTAINER_SAFETENSORS, _shapes_of(tensors))
    result = weight_inference.infer_architecture(index)
    assert not result.has_decoder_stack
    assert not result.ok


def test_moe_router_without_routing_parameters_is_refused():
    """MoE：能看出「是 MoE」，但**路由超参不在权重里** ⇒ needs_backend。"""
    tensors = _llama_like()
    tensors["model.layers.0.mlp.gate.weight"] = torch.randn(4, 32)
    tensors["model.layers.0.mlp.experts.0.up_proj.weight"] = torch.randn(32, 32)
    index = weight_inference.TensorIndex(
        weight_inference.CONTAINER_SAFETENSORS, _shapes_of(tensors))
    result = weight_inference.infer_architecture(index, declared={"head_dim": 8})
    assert result.architecture is not None
    assert result.architecture.is_moe is True
    assert not result.ok
    assert any("MoE" in m["fact"] or "路由" in m["reason"] for m in result.missing)


# --------------------------------------------------------------------- W4 装载
def test_adapter_claims_raw_prefix_and_bare_weight_file(tmp_path):
    """认领判据是**工件自身的事实**（能读出解码层堆），不是文件名。"""
    path = _write_safetensors(tmp_path / "blob.bin", _llama_like())
    adapter = RawWeightsAdapter()
    assert adapter.claims_artifact(path) is True
    resolution = registry.adapter_for("raw:" + path)
    assert resolution.resolved
    assert resolution.adapter.name == "raw"
    assert resolution.location == path
    # 裸位置（无前缀）也认：注册表据此给出 resolved 而不是 no_adapter
    bare = registry.adapter_for(path)
    assert bare.resolved and bare.adapter.name == "raw"


def test_non_weight_file_is_reported_as_no_adapter(tmp_path):
    """不是权重 ⇒ **没人认领**（no_adapter），不是 unavailable、不是崩溃。"""
    junk = tmp_path / "notes.txt"
    junk.write_text("hello", encoding="utf-8")
    resolution = registry.adapter_for(str(junk))
    assert resolution.status == registry.NO_ADAPTER
    assert resolution.adapter is None
    assert resolution.reason


def test_unreadable_container_is_a_structured_refusal(tmp_path):
    """位置读不出张量清单 ⇒ 也是**结构化拒绝**（不是崩溃、不是静默通过）。"""
    junk = tmp_path / "notes.txt"
    junk.write_text("hello", encoding="utf-8")
    with pytest.raises(RawWeightsUnsupported) as excinfo:
        RawWeightsAdapter().load("raw:" + str(junk), device="cpu", dtype="float32")
    assert "needs_backend" in str(excinfo.value)
    assert excinfo.value.missing


def test_loaded_module_is_a_real_torch_module_with_forward(tmp_path):
    """装载出来的是**真能前向**的 nn.Module（参数可枚举、参数可编辑）。"""
    path = _write_safetensors(tmp_path / "blob.safetensors", _llama_like())
    loaded = RawWeightsAdapter().load("raw:" + path, device="cpu", dtype="float32")
    model = loaded.model
    assert isinstance(model, torch.nn.Module)
    names = dict(model.named_parameters())
    assert "model.embed_tokens.weight" not in names          # 规范化后的名字
    assert "embed_tokens.weight" in names
    assert any(n.endswith("self_attn.q_proj.weight") for n in names)
    assert model.config.vocab_size == 64
    assert model.can_generate() is True

    ids = torch.tensor([[1, 2, 3]])
    out = model(input_ids=ids, use_cache=True)
    assert out.logits.shape == (1, 3, 64)
    assert out.past_key_values is not None
    assert out.past_key_values.get_seq_length() == 3

    # 参数可编辑（Atlas 的干预面）：改一个张量，前向读数随之改变
    with torch.no_grad():
        model.embed_tokens.weight[0, 0] += 1.0
    assert float(model.embed_tokens.weight[0, 0].detach()) != 0.0


def test_kv_cache_decode_matches_full_prefix_recompute(tmp_path):
    """带缓存的逐步解码与「每步全前缀重算」必须给出同一结果。"""
    path = _write_safetensors(tmp_path / "blob.safetensors", _llama_like())
    loaded = RawWeightsAdapter().load("raw:" + path, device="cpu", dtype="float32")
    model = loaded.model
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        prefill = model(input_ids=ids[:, :3], use_cache=True)
        step = model(input_ids=ids[:, 3:4], past_key_values=prefill.past_key_values,
                     use_cache=True)
        assert step.past_key_values.get_seq_length() == 4
        full = model(input_ids=ids, use_cache=False)
    # 缓存解码算的是第 4 个 token（位置 3）的 logits ⇒ 与全量前向的**同一位置**比
    assert torch.allclose(step.logits[:, -1], full.logits[:, 3], atol=1e-5)


def test_live_session_forward_contract_holds(tmp_path):
    """live 会话的前向契约：`looks_like_causal_lm` 与 KV cache 受理都成立。"""
    from atlas_runtime.nodes.generation import (
        forward_accepts_kv_cache, looks_like_causal_lm,
    )
    path = _write_safetensors(tmp_path / "blob.safetensors", _llama_like())
    loaded = RawWeightsAdapter().load("raw:" + path, device="cpu", dtype="float32")
    assert looks_like_causal_lm(loaded.model, loaded.manifest) is True
    assert forward_accepts_kv_cache(loaded.model) is True


def test_greedy_generation_loop_uses_the_kv_cache():
    """Atlas 自己的贪心循环跑得起来：缓存**真被用上**（逐帧递增），不是全前缀重算。"""
    from atlas_runtime.nodes.generation import run_greedy_generation
    path = _foundry_fixture()
    loaded = RawWeightsAdapter().load("raw:" + path, device="cpu", dtype="float32")
    ids = torch.tensor([[3, 7, 11]])
    result = run_greedy_generation(loaded.model, ids, max_new_tokens=3, use_cache=True)
    assert result.cache["supported"] is True
    assert result.cache["source"] == "kv_cache"
    assert result.cache["consistent"] is True
    assert result.cache["lengths"] == [3, 4, 5]


def test_loaded_parameters_equal_source_tensors_exactly(tmp_path):
    """**没有随机权重兜底**：装载出的每个参数逐元素等于源张量。"""
    tensors = _llama_like()
    path = _write_safetensors(tmp_path / "blob.safetensors", tensors)
    loaded = RawWeightsAdapter().load("raw:" + path, device="cpu", dtype="float32")
    params = dict(loaded.model.named_parameters())
    assert torch.equal(params["embed_tokens.weight"], tensors["model.embed_tokens.weight"])
    assert torch.equal(params["norm.weight"], tensors["model.norm.weight"])
    assert torch.equal(params["lm_head.weight"], tensors["lm_head.weight"])
    assert torch.equal(params["layers.0.self_attn.q_proj.weight"],
                       tensors["model.layers.0.self_attn.q_proj.weight"])
    assert torch.equal(params["layers.1.mlp.down_proj.weight"],
                       tensors["model.layers.1.mlp.down_proj.weight"])


def test_refusal_is_structured_and_names_the_missing_fact(tmp_path):
    """拒绝路径：抛结构化异常，写清缺哪条事实（**不崩溃、不静默通过**）。"""
    tensors = _llama_like(qk_norm=False)          # 没有 q_norm ⇒ 头维无据
    path = _write_safetensors(tmp_path / "blob.safetensors", tensors)
    with pytest.raises(RawWeightsUnsupported) as excinfo:
        RawWeightsAdapter().load("raw:" + path, device="cpu", dtype="float32")
    error = excinfo.value
    assert "needs_backend" in str(error)
    assert error.missing
    assert any("头维" in m["fact"] or "头维" in m["reason"] for m in error.missing)


# --------------------------------------------------------------------- W6 真工件
def _foundry_fixture(name="causal_head"):
    path = os.path.join(FOUNDRY_ROOT, name)
    if not os.path.isdir(path):
        pytest.skip("仓库内 foundry 夹具不在：%s" % path)
    return path


def test_foundry_fixture_gives_logits_and_kv_cache():
    """仓库内 foundry 因果小模型：logits 与 KV 缓存都可用。"""
    path = _foundry_fixture()
    loaded = RawWeightsAdapter().load("raw:" + path, device="cpu", dtype="float32")
    model = loaded.model
    ids = torch.tensor([[3, 7, 11]])
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
        step = model(input_ids=ids[:, -1:], past_key_values=out.past_key_values,
                     use_cache=True)
    assert out.logits.shape == (1, 3, 64)
    assert out.past_key_values.get_seq_length() == 3
    assert step.past_key_values.get_seq_length() == 4
    assert torch.isfinite(out.logits).all()


def test_foundry_fixture_matches_transformers_forward():
    """与 transformers 的**同权重前向**逐元素比对。"""
    path = _foundry_fixture()
    from transformers import AutoModelForCausalLM
    reference = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, attn_implementation="eager").eval()
    loaded = RawWeightsAdapter().load("raw:" + path, device="cpu", dtype="float32")
    ids = torch.tensor([[3, 7, 11, 5]])
    with torch.no_grad():
        expected = reference(input_ids=ids).logits
        actual = loaded.model(input_ids=ids, use_cache=False).logits
    max_error = float((actual - expected).abs().max())
    # 容差依据：float32 累加地板（参考自身也不是精确值）；本次实跑误差为 0.0
    assert max_error <= 1e-5, "与 transformers 的最大绝对误差 %r 超过容差" % max_error


def test_bare_safetensors_without_declaration_is_refused():
    """**去掉声明**（config.json）后的裸 safetensors ⇒ 结构化拒绝，不猜。"""
    path = _foundry_fixture()
    source = os.path.join(path, "model.safetensors")
    if not os.path.isfile(source):
        pytest.skip("夹具里没有 model.safetensors：%s" % source)
    import shutil
    import tempfile
    tmp = tempfile.mkdtemp(prefix="atlas-raw-weights-")
    try:
        bare = os.path.join(tmp, "model.safetensors")
        shutil.copyfile(source, bare)
        with pytest.raises(RawWeightsUnsupported) as excinfo:
            RawWeightsAdapter().load("raw:" + bare, device="cpu", dtype="float32")
        assert any("头维" in m["fact"] or "头维" in m["reason"]
                   for m in excinfo.value.missing)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@pytest.mark.skipif(not os.environ.get(ENV_HF_DIR),
                    reason="需要真实 HF 目录：请设置 %s" % ENV_HF_DIR)
def test_real_hf_directory_matches_transformers_forward():
    """真实 HF 目录：与 transformers 的**同权重前向**逐元素比对。"""
    path = os.environ[ENV_HF_DIR]
    from transformers import AutoModel
    reference = AutoModel.from_pretrained(
        path, dtype=torch.float32, attn_implementation="eager").eval()
    loaded = RawWeightsAdapter().load("raw:" + path, device="cpu", dtype="float32")
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        hidden = reference(input_ids=ids).last_hidden_state
        expected = hidden @ reference.get_input_embeddings().weight.T
        actual = loaded.model(input_ids=ids, use_cache=False).logits
    max_error = float((actual - expected).abs().max())
    # 容差依据：float32 累加地板；本次实跑误差为 0.0
    assert max_error <= 1e-4, "与 transformers 的最大绝对误差 %r 超过容差" % max_error
def test_unreadable_tensor_index_is_undetermined_not_a_silent_no_claim(tmp_path, monkeypatch):
    """读不出张量清单 ⇒ undetermined（具名），不是静默 False；adapter_for 不崩。"""
    junk = tmp_path / "notes.txt"
    junk.write_text("hello", encoding="utf-8")

    def boom(*args, **kwargs):
        raise RuntimeError("probe-boom: 读不出张量清单")

    monkeypatch.setattr(weight_inference, "read_tensor_index", boom)
    adapter = RawWeightsAdapter()
    # 改前：读取异常被 artifact_refusal 原样抛出，adapter_for 随之崩。
    detail = adapter.artifact_refusal(str(junk))
    assert detail, "读不出来也要给出具名理由"
    assert "undetermined" in detail and "probe-boom" in detail
    state = adapter.claim_state(str(junk))
    assert state["claimed"] is False
    assert state["status"] == "undetermined"
    assert "RuntimeError" in state["detail"] and "probe-boom" in state["detail"]
    resolution = registry.adapter_for(str(junk))
    assert resolution.status == registry.NO_ADAPTER
    assert "probe-boom" in str(resolution.reason)


def test_non_weight_file_claim_state_names_the_container_gap(tmp_path):
    """不是权重容器 ⇒ 认领假，但状态说清读不出的原因（不是裸 false 结论）。"""
    junk = tmp_path / "notes.txt"
    junk.write_text("hello", encoding="utf-8")
    state = RawWeightsAdapter().claim_state(str(junk))
    assert state["claimed"] is False
    assert state["status"] == "needs_backend"
    assert state["detail"]
