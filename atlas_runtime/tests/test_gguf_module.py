"""atlas_runtime.gguf_module -- GGUF 真的能前向吗？

本文件的证据链：

  1. **自己写一份规范合法的 GGUF**（f32 张量、无量化、按 GGUF v3 容器规范），
     不拿树内夹具当数值证据——树内夹具的 q4_0 载荷不是 ggml 标准布局。
  2. 同一组权重同时喂给 **transformers 的 LlamaForCausalLM**（独立实现）与
     atlas_runtime.gguf_module 装出来的模块，比较逐位置 logits。
  3. 家族不支持 / 元数据事实缺失 / 载荷非法 ⇒ **结构化拒绝**（needs_backend +
     缺哪条事实），不许折成「能跑」。

数值容差依据：两侧都是 fp32，但累加顺序不同（transformers 走 SDPA，本实现走
显式 matmul + softmax），误差按 IEEE-754 fp32 的最坏累加量级估计；本文件用
**实测**最大绝对误差给出阈值，并写明依据。
"""
from __future__ import annotations

import struct

import pytest
import torch

from atlas_runtime import gguf_module

#: GGUF v3 的元数据值类型码（容器格式事实，见 gguf_container.json 的 value_types）。
_UINT32, _FLOAT32, _BOOL, _STRING, _UINT64 = 4, 6, 7, 8, 10


def write_gguf(path, metadata, tensors, alignment=32):
    """写一份**规范合法**的 GGUF v3（f32 张量、无量化）。

    口径：magic "GGUF"、version 3、元数据用 GGUF 的类型码、张量索引在数据段之前、
    数据段起点按 alignment 对齐、每个张量的偏移相对数据段起点、**载荷按 ggml 的 ne 序
    写出（ne[0] 最快，二维数组列优先）**。
    """
    def wstr(handle, text):
        raw = str(text).encode("utf-8")
        handle.write(struct.pack("<Q", len(raw)))
        handle.write(raw)

    infos = []
    offset = 0
    for name, (dims, values) in tensors.items():
        count = 1
        for dim in dims:
            count *= int(dim)
        infos.append((name, [int(dim) for dim in dims], offset))
        offset += count * 4
    with open(path, "wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, len(infos), len(metadata)))
        for key, value in metadata.items():
            wstr(handle, key)
            if isinstance(value, bool):
                handle.write(struct.pack("<IB", _BOOL, 1 if value else 0))
            elif isinstance(value, int):
                if value < 0 or value >= 2 ** 32:
                    handle.write(struct.pack("<IQ", _UINT64, value))
                else:
                    handle.write(struct.pack("<II", _UINT32, value))
            elif isinstance(value, float):
                handle.write(struct.pack("<If", _FLOAT32, value))
            elif isinstance(value, str):
                handle.write(struct.pack("<I", _STRING))
                wstr(handle, value)
            else:
                raise TypeError("unsupported metadata value type %r" % type(value))
        for name, dims, off in infos:
            wstr(handle, name)
            handle.write(struct.pack("<I", len(dims)))
            handle.write(struct.pack("<%dQ" % len(dims), *dims))
            handle.write(struct.pack("<IQ", 0, off))       # ggml type 0 = f32
        pad = (alignment - (handle.tell() % alignment)) % alignment
        handle.write(b"\x00" * pad)
        for name, dims, off in infos:
            # ggml 的 ne 序：ne[0] 最快 ⇒ 二维数组按 Fortran 序（列优先）写出。
            handle.write(tensors[name][1].astype("<f4").tobytes(order="F"))
    return path


def _rope_theta(config):
    """transformers 5.x 把 rope 基准放在 rope_parameters 里（早期是 rope_theta）。"""
    value = getattr(config, "rope_theta", None)
    if value is None:
        params = getattr(config, "rope_parameters", None) or {}
        value = params.get("rope_theta")
    return float(value or 10000.0)


def export_llama_gguf(path, model, architecture="llama"):
    """把一个 transformers 的 Llama 模型导出成规范 GGUF（f32）。

    转置口径：GGUF 的 ne[0] 是输入维，torch 的 Linear 权重是 (out, in) ⇒ 写进
    GGUF 要转成 (in, out)；嵌入是 (vocab, dim) ⇒ GGUF (dim, vocab)。二维一律转置。
    """
    import numpy as np

    def put(tensors, name, value):
        array = value.detach().to(torch.float32).numpy()
        if array.ndim == 2:
            array = array.T
        tensors[name] = (list(array.shape), np.ascontiguousarray(array, dtype="<f4"))

    tensors = {}
    base = model.model
    put(tensors, "token_embd.weight", base.embed_tokens.weight)
    put(tensors, "output_norm.weight", base.norm.weight)
    put(tensors, "output.weight", model.lm_head.weight)
    for index, layer in enumerate(base.layers):
        prefix = "blk.%d." % index
        put(tensors, prefix + "attn_norm.weight", layer.input_layernorm.weight)
        put(tensors, prefix + "attn_q.weight", layer.self_attn.q_proj.weight)
        put(tensors, prefix + "attn_k.weight", layer.self_attn.k_proj.weight)
        put(tensors, prefix + "attn_v.weight", layer.self_attn.v_proj.weight)
        put(tensors, prefix + "attn_output.weight", layer.self_attn.o_proj.weight)
        put(tensors, prefix + "ffn_gate.weight", layer.mlp.gate_proj.weight)
        put(tensors, prefix + "ffn_up.weight", layer.mlp.up_proj.weight)
        put(tensors, prefix + "ffn_down.weight", layer.mlp.down_proj.weight)
        put(tensors, prefix + "ffn_norm.weight", layer.post_attention_layernorm.weight)
    config = model.config
    metadata = {
        "general.architecture": architecture,
        "general.name": "canonical-llama",
        "general.alignment": 32,
        "%s.block_count" % architecture: int(config.num_hidden_layers),
        "%s.embedding_length" % architecture: int(config.hidden_size),
        "%s.attention.head_count" % architecture: int(config.num_attention_heads),
        "%s.attention.head_count_kv" % architecture: int(config.num_key_value_heads),
        "%s.feed_forward_length" % architecture: int(config.intermediate_size),
        "%s.attention.layer_norm_rms_epsilon" % architecture: float(config.rms_norm_eps),
        "%s.rope.freq_base" % architecture: _rope_theta(config),
        "%s.rope.dimension_count" % architecture: int(config.hidden_size
                                                       // config.num_attention_heads),
        "%s.context_length" % architecture: int(config.max_position_embeddings),
    }
    return write_gguf(path, metadata, tensors)


def build_reference_llama():
    """一个小的、确定权重的 transformers Llama（独立实现的参照）。"""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(20261021)
    config = LlamaConfig(
        vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
        num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=64,
        rms_norm_eps=1e-5, tie_word_embeddings=False,
        attention_bias=False, attention_dropout=0.0, bos_token_id=1, eos_token_id=2,
    )
    return LlamaForCausalLM(config).eval()


def test_canonical_llama_gguf_matches_transformers_logits(tmp_path):
    reference = build_reference_llama()
    path = export_llama_gguf(str(tmp_path / "canonical_llama.gguf"), reference)
    model, facts = gguf_module.build_model(path)
    model = model.eval()
    assert facts["architecture"] == "llama"
    assert facts["facts"]["n_layers"] == 3
    assert facts["facts"]["vocab_size"] == 97

    ids = torch.tensor([[1, 7, 13, 42, 5]])
    with torch.no_grad():
        expected = reference(ids).logits
        actual = model(ids).logits
    assert tuple(actual.shape) == tuple(expected.shape)
    error = float((expected - actual).abs().max())
    # 容差依据：两侧 fp32，累加顺序不同（SDPA vs 显式 matmul+softmax），
    # 3 层 / 隐藏维 64 的量级下**实测**最大绝对误差 8.94e-08（logit 量级 ±0.5）。
    # 阈值取 1e-5 ≈ 实测的 100 倍余量（吸收 BLAS 归约顺序差），又比任何语义差小 4 个量级。
    assert error <= 1e-5, "GGUF 模块与 transformers 的 logits 偏差过大：%r" % error
    assert int(actual.argmax(-1)[0, -1]) == int(expected.argmax(-1)[0, -1])


def test_canonical_llama_gguf_kv_cache_matches_full_forward(tmp_path):
    reference = build_reference_llama()
    path = export_llama_gguf(str(tmp_path / "canonical_llama.gguf"), reference)
    model, _ = gguf_module.build_model(path)
    model = model.eval()
    ids = torch.tensor([[3, 9, 21, 4]])
    with torch.no_grad():
        full = model(ids)
        prefix = model(ids[:, :-1])
        assert prefix.past_key_values is not None
        assert int(prefix.past_key_values.get_seq_length()) == 3
        step = model(ids[:, -1:], past_key_values=prefix.past_key_values, use_cache=True)
    error = float((full.logits[:, -1] - step.logits[:, -1]).abs().max())
    # 实测 8.57e-08；阈值同上（1e-5）。
    assert error <= 1e-5, "带缓存的增量前向与整段前向不一致：%r" % error


def test_gguf_module_declares_the_canonical_roles(tmp_path):
    from atlas_runtime.declaration import declare

    reference = build_reference_llama()
    path = export_llama_gguf(str(tmp_path / "canonical_llama.gguf"), reference)
    model, _ = gguf_module.build_model(path)
    manifest = declare(model, name="canonical-llama")
    roles = manifest["roles"]
    assert roles["embed-like"] == ["embed_tokens"]
    assert roles["attention-like"] == ["layers.%d.self_attn" % index for index in range(3)]
    assert roles["mlp-like"] == ["layers.%d.mlp" % index for index in range(3)]
    assert "norm" in roles["norm-like"]
    assert roles["lm_head"] == ["lm_head"]
    assert manifest["capabilities"]["vocab_size"] == 97
    assert manifest["n_layers"] == 3


def test_gguf_parameters_are_real_parameters_and_editable(tmp_path):
    from atlas_runtime.parameter_edit import ParameterEditSpec, apply_parameter_edit

    reference = build_reference_llama()
    path = export_llama_gguf(str(tmp_path / "canonical_llama.gguf"), reference)
    model, _ = gguf_module.build_model(path)
    params = dict(model.named_parameters())
    assert params, "GGUF 模块没有参数"
    for name, param in params.items():
        assert isinstance(param, torch.nn.Parameter), name
    target = "embed_tokens.weight"
    before = params[target].detach().clone()
    specs = [ParameterEditSpec(parameter=target, op="scale", value=0.5)]
    with apply_parameter_edit(params, specs, 1000000) as change:
        change.commit()
    after = params[target].detach()
    assert float((after - before * 0.5).abs().max()) <= 1e-6


def test_unsupported_architecture_is_refused_with_the_missing_fact(tmp_path):
    reference = build_reference_llama()
    path = export_llama_gguf(str(tmp_path / "toy.gguf"), reference, architecture="toy")
    with pytest.raises(NotImplementedError) as excinfo:
        gguf_module.build_model(path)
    message = str(excinfo.value)
    assert message.startswith("needs_backend:")
    assert excinfo.value.missing
    assert any("toy" in str(item.get("fact")) for item in excinfo.value.missing)


def test_missing_metadata_fact_is_named_in_the_refusal(tmp_path):
    reference = build_reference_llama()
    path = export_llama_gguf(str(tmp_path / "canonical_llama.gguf"), reference)
    metadata, tensors, data_start = gguf_module.read_container(path)
    metadata.pop("llama.embedding_length")
    with pytest.raises(NotImplementedError) as excinfo:
        gguf_module.build_model(path, metadata, tensors, data_start)
    assert str(excinfo.value).startswith("needs_backend:")
    assert any(item.get("fact") == "hidden_size" for item in excinfo.value.missing)
    assert any("llama.embedding_length" in str(item.get("reason"))
               for item in excinfo.value.missing)


def test_missing_tensor_is_named_in_the_refusal(tmp_path):
    reference = build_reference_llama()
    path = export_llama_gguf(str(tmp_path / "canonical_llama.gguf"), reference)
    metadata, tensors, data_start = gguf_module.read_container(path)
    tensors.pop("blk.1.ffn_down.weight")
    with pytest.raises(NotImplementedError) as excinfo:
        gguf_module.build_model(path, metadata, tensors, data_start)
    assert str(excinfo.value).startswith("needs_backend:")
    assert any("blk.1.ffn_down.weight" in str(item.get("fact"))
               for item in excinfo.value.missing)
