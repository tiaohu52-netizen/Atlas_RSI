"""树内 GGUF 夹具的**合法性 + 精确数值 + 字节可复算**合同。

四条合同：

  1. **合法**：夹具按容器表登记的 ggml **标准块布局**解码后零非有限值；量化块的
     缩放因子在**块首**（block_q4_0 = {d, qs[16]}）。
  2. **精确数值**：f32 夹具（量化有误差 ⇒ 不能当精确基准）与 **transformers 的
     LlamaForCausalLM**（独立实现）在同一组 token id 上：逐位置 logits 一致
     （阈值 1e-5）、argmax 全同、贪心续写一致。
  3. **独立标准读取器**：给出本机 llama.cpp 构建（环境变量）时，逐张量与 libggml 的
     to_float（dequantize_row_*）**逐位**一致；没给就跳过（发布树里没有本机工件）。
  4. **字节可复算**：发布树里的每个夹具字节 == 布局表 spec 经固定 seed 在**临时目录**
     里 force 重生成的字节；sha256 记的是这份复算合同的结果，不是手写基准。

本文件不写死任何本机绝对路径：独立读取器的库路径走环境变量。
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import struct

import numpy as np
import pytest

from atlas_runtime import gguf_quant
from atlas_runtime.weights_families import FIXTURE_DIR, build_fixture

#: 树内全部夹具（名字属于布局表；这里只是测试矩阵）。
FIXTURES = ["dense_llama", "gpt2_style", "mixed_qwen35", "moe_mixtral", "dense_llama_f32"]

#: 布局表 spec + 固定 seed 的复算结果（sha256）。夹具字节一变这里先红；
#: 重生成并逐个比对一致后才更新，因此它记录的是生成器的输出，不是现状。
FIXTURE_DIGESTS = {
    "dense_llama": "a4114281967e8808b9044074901237b1d9281e05c92596dbf1c1b3bfe7613a96",
    "gpt2_style": "880351e3e89dd565ac1ae7e5a08ae699d12b0f76c80bf728f1596af93deec4d0",
    "mixed_qwen35": "461d30b3f0dbaeb1bf3bbac014b0fbaf646df40c111a3309772ac8ba5c812f16",
    "moe_mixtral": "66cecfe5efcc70b907e253fc3ca060fa2fd83ba6d4cdcf2e205364afdf8dc4bd",
    "dense_llama_f32": "961b1639c77ba77b0f6e4f2c20b647368639c611d2afa5b35db4235c25c1d1d2",
}


def _digest(path):
    """文件的 sha256（分块读，不整块进内存）。"""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _loaded(path):
    with open(path, "rb") as handle:
        return handle.read()


def _segments(ggml_type):
    """容器表登记的标准块布局：{role: (offset, bytes)}。"""
    entry = gguf_quant.lookup(int(ggml_type))
    return {str(seg["role"]): (int(seg["offset"]), int(seg["bytes"]))
            for seg in entry["segments"]}

def _raw_payload(path, data_start, kind, dims, offset):
    """张量载荷的原始字节（不经解码器）。"""
    entry = gguf_quant.lookup(int(kind))
    count = 1
    for dim in dims:
        count *= int(dim)
    if "element_struct" in entry:
        width = int(np.dtype("<" + str(entry["element_struct"])).itemsize)
        nbytes = count * width
    else:
        nbytes = (count // int(entry["block_elements"])) * int(entry["block_bytes"])
    with open(path, "rb") as handle:
        handle.seek(int(data_start) + int(offset))
        return handle.read(nbytes)


def _fixture_path(name):
    """发布树里的夹具路径。只读：缺文件是一条失败的用例，不是一次隐式重生成。"""
    path = os.path.join(FIXTURE_DIR, name + ".gguf")
    assert os.path.isfile(path), "missing shipped fixture: %s" % path
    return path


def test_digests_cover_the_whole_matrix():
    """矩阵里每个夹具都有一条复算结果，没有漏登记的夹具。"""
    assert sorted(FIXTURE_DIGESTS) == sorted(FIXTURES)


@pytest.mark.parametrize("fixture_name", FIXTURES)
def test_shipped_bytes_match_the_regeneration_digest(fixture_name):
    """发布树里的字节 == 复算合同登记的 sha256。"""
    path = _fixture_path(fixture_name)
    assert _digest(path) == FIXTURE_DIGESTS[fixture_name], (fixture_name, path)


@pytest.mark.parametrize("fixture_name", FIXTURES)
def test_regenerating_into_a_temp_dir_reproduces_the_shipped_bytes(fixture_name, tmp_path):
    """同一 spec 在临时目录里 force 重生成 ⇒ 与发布字节逐字节一致。"""
    shipped = _fixture_path(fixture_name)
    info = build_fixture(fixture_name, out_dir=str(tmp_path), force=True)
    assert _digest(info["path"]) == FIXTURE_DIGESTS[fixture_name]
    assert _loaded(info["path"]) == _loaded(shipped), fixture_name


def _decode(path, data_start, tensors, name):
    kind, dims, offset = tensors[name]
    return gguf_quant.decode_tensor(path, data_start, {
        "ggml_type": int(kind), "dims": [int(d) for d in dims], "offset": int(offset)})


# --------------------------------------------------------------------------- 1. 合法


@pytest.mark.parametrize("fixture_name", FIXTURES)
def test_fixture_decodes_to_finite_values(fixture_name):
    """每个张量按标准块布局解码后**零非有限值**。"""
    path = _fixture_path(fixture_name)
    meta, tensors, data_start = gguf_quant.read_index(path)
    assert tensors, fixture_name
    for name in sorted(tensors):
        values = _decode(path, data_start, tensors, name)
        finite = np.isfinite(values)
        assert finite.all(), (fixture_name, name, int((~finite).sum()))


@pytest.mark.parametrize("fixture_name", FIXTURES)
def test_fixture_quantized_blocks_put_the_scale_at_the_block_head(fixture_name):
    """量化块按 ggml 标准布局写：**缩放因子在块首**、码段在后。"""
    path = _fixture_path(fixture_name)
    meta, tensors, data_start = gguf_quant.read_index(path)
    seen_blocks = 0
    quantized = 0
    for name in sorted(tensors):
        kind, dims, offset = tensors[name]
        entry = gguf_quant.lookup(int(kind))
        if "element_struct" in entry:
            continue
        quantized += 1
        segments = _segments(int(kind))
        assert "scale" in segments, (fixture_name, name)
        assert segments["scale"][0] == 0, (fixture_name, name, segments)
        width = int(entry["block_bytes"])
        raw = _raw_payload(path, data_start, kind, dims, offset)
        for start in range(0, len(raw), width):
            scale = struct.unpack("<e", raw[start:start + 2])[0]
            assert np.isfinite(scale) and scale > 0, (fixture_name, name, scale)
            seen_blocks += 1
    # 有量化张量的夹具必须真的见到块；没有量化张量的夹具（f16/f32）不强制。
    assert (seen_blocks > 0) == (quantized > 0), (fixture_name, seen_blocks, quantized)


@pytest.mark.parametrize("fixture_name", FIXTURES)
def test_fixture_decoded_values_follow_the_documented_affine_rule(fixture_name):
    """解码值 == 缩放因子 × (码 + bias)：文件字节与解码器口径自洽。"""
    path = _fixture_path(fixture_name)
    meta, tensors, data_start = gguf_quant.read_index(path)
    for name in sorted(tensors):
        kind, dims, offset = tensors[name]
        entry = gguf_quant.lookup(int(kind))
        if "element_struct" in entry:
            continue
        segments = _segments(int(kind))
        width = int(entry["block_bytes"])
        bias = float(entry["code_bias"])
        codes_offset, codes_width = segments["codes"]
        raw = _raw_payload(path, data_start, kind, dims, offset)
        values = _decode(path, data_start, tensors, name)
        flat = values.ravel(order="F")
        position = 0
        for start in range(0, len(raw), width):
            scale = struct.unpack("<e", raw[start:start + 2])[0]
            chunk = raw[start + codes_offset:start + codes_offset + codes_width]
            packed = [value & 0x0F for value in chunk] + [value >> 4 for value in chunk]
            expected = np.array([scale * (code + bias) for code in packed], dtype=np.float32)
            assert np.array_equal(flat[position:position + len(packed)], expected), (fixture_name, name)
            position += len(packed)


# --------------------------------------------------------------------------- 2. 精确数值（transformers 参照）


def _reference_llama(path):
    """从夹具的字节造一个 transformers 的 Llama（独立实现的参照）。"""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    meta, tensors, data_start = gguf_quant.read_index(path)

    def matrix(name):
        values = _decode(path, data_start, tensors, name)
        # GGUF 的 ne[0] 是输入维 ⇒ 解出来是 (in, out)；torch 的 Linear 权重是 (out, in)。
        return np.ascontiguousarray(values.T, dtype=np.float32)

    def vector(name):
        values = _decode(path, data_start, tensors, name)
        return np.ascontiguousarray(values.reshape(-1), dtype=np.float32)

    arch = str(meta["general.architecture"])
    config = LlamaConfig(
        vocab_size=int(meta["tokenizer.ggml.tokens.length"]),
        hidden_size=int(meta["%s.embedding_length" % arch]),
        intermediate_size=int(meta["%s.feed_forward_length" % arch]),
        num_hidden_layers=int(meta["%s.block_count" % arch]),
        num_attention_heads=int(meta["%s.attention.head_count" % arch]),
        num_key_value_heads=int(meta["%s.attention.head_count_kv" % arch]),
        max_position_embeddings=int(meta["%s.context_length" % arch]),
        rms_norm_eps=float(meta["%s.attention.layer_norm_rms_epsilon" % arch]),
        tie_word_embeddings=False,
        attention_bias=False,
        attention_dropout=0.0,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = LlamaForCausalLM(config).eval()
    with torch.no_grad():
        base = model.model
        base.embed_tokens.weight.copy_(torch.from_numpy(matrix("token_embd.weight")))
        base.norm.weight.copy_(torch.from_numpy(vector("output_norm.weight")))
        model.lm_head.weight.copy_(torch.from_numpy(matrix("output.weight")))
        for index, layer in enumerate(base.layers):
            prefix = "blk.%d." % index
            layer.input_layernorm.weight.copy_(
                torch.from_numpy(vector(prefix + "attn_norm.weight")))
            layer.post_attention_layernorm.weight.copy_(
                torch.from_numpy(vector(prefix + "ffn_norm.weight")))
            layer.self_attn.q_proj.weight.copy_(
                torch.from_numpy(matrix(prefix + "attn_q.weight")))
            layer.self_attn.k_proj.weight.copy_(
                torch.from_numpy(matrix(prefix + "attn_k.weight")))
            layer.self_attn.v_proj.weight.copy_(
                torch.from_numpy(matrix(prefix + "attn_v.weight")))
            layer.self_attn.o_proj.weight.copy_(
                torch.from_numpy(matrix(prefix + "attn_output.weight")))
            layer.mlp.gate_proj.weight.copy_(
                torch.from_numpy(matrix(prefix + "ffn_gate.weight")))
            layer.mlp.up_proj.weight.copy_(
                torch.from_numpy(matrix(prefix + "ffn_up.weight")))
            layer.mlp.down_proj.weight.copy_(
                torch.from_numpy(matrix(prefix + "ffn_down.weight")))
    return model


def _greedy(model, ids, steps):
    import torch

    tokens = list(ids)
    with torch.no_grad():
        for _ in range(steps):
            out = model(torch.tensor([tokens]))
            tokens.append(int(out.logits[0, -1].argmax().item()))
    return tokens


def test_f32_fixture_matches_transformers_logits():
    """f32 夹具 ⇒ 与 transformers 的逐位置 logits 必须一致（量化误差为 0）。"""
    import torch

    from atlas_runtime import gguf_module

    path = _fixture_path("dense_llama_f32")
    reference = _reference_llama(path)
    model, facts = gguf_module.build_model(path)
    model = model.eval()

    ids = torch.tensor([[1, 7, 13, 5, 2]])
    with torch.no_grad():
        expected = reference(ids).logits
        actual = model(ids).logits
    assert tuple(actual.shape) == tuple(expected.shape)
    error = float((expected - actual).abs().max())
    # 容差依据：两侧 fp32，累加顺序不同（SDPA vs 显式 matmul+softmax）；2 层 / 隐藏维 64
    # 的量级下误差远小于 1e-5。
    assert error <= 1e-5, "GGUF 模块与 transformers 的 logits 偏差过大：%r" % error
    assert bool((expected.argmax(-1) == actual.argmax(-1)).all())


def test_f32_fixture_greedy_continuation_matches_transformers():
    """同一组 token id 上的贪心续写必须逐 token 相同。"""
    from atlas_runtime import gguf_module

    path = _fixture_path("dense_llama_f32")
    reference = _reference_llama(path)
    model, _ = gguf_module.build_model(path)
    model = model.eval()
    start = [1, 7, 13]
    mine = _greedy(model, start, 6)
    theirs = _greedy(reference, start, 6)
    assert mine == theirs, (mine, theirs)


# --------------------------------------------------------------------------- 3. 独立标准读取器


def _reference_blocks(ggml_type, raw, count):
    """独立标准读取器（llama.cpp 的 dequantize_row_* / fp16 转换）。

    用环境变量给出 libggml-base.so；没有就返回 None（发布树里没有本机工件）。

    ggml_type_traits 的字段布局随 llama.cpp 版本变；**先核对**（类型名 / 块长 /
    每块字节数）再调用：对不上就返回 None（跳过），不崩、不给假读数。
    """
    lib_path = os.environ.get("ATLAS_GGML_BASE_LIB", "").strip()
    if not lib_path or not os.path.exists(lib_path):
        return None

    class TypeTraits(ctypes.Structure):
        _fields_ = [
            ("type_name", ctypes.c_char_p),
            ("blck_size", ctypes.c_int64),
            ("_pad0", ctypes.c_int64),
            ("type_size", ctypes.c_int64),
            ("is_quantized", ctypes.c_int64),
            ("to_float", ctypes.CFUNCTYPE(None,
                                         ctypes.POINTER(ctypes.c_float),
                                         ctypes.POINTER(ctypes.c_float),
                                         ctypes.c_int64)),
            ("from_float", ctypes.c_void_p),
            ("_pad1", ctypes.c_void_p),
        ]

    lib = ctypes.CDLL(lib_path)
    lib.ggml_get_type_traits.restype = ctypes.POINTER(TypeTraits)
    lib.ggml_get_type_traits.argtypes = [ctypes.c_int]
    lib.ggml_fp16_to_fp32_row.restype = None
    lib.ggml_fp16_to_fp32_row.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]

    entry = gguf_quant.lookup(int(ggml_type))
    ident = str(entry["id"])
    if ident == "f32":
        return np.frombuffer(bytes(raw), dtype="<f4").copy()
    if ident == "f16":
        src = ctypes.create_string_buffer(bytes(raw), len(raw))
        dst = (ctypes.c_float * int(count))()
        lib.ggml_fp16_to_fp32_row(ctypes.cast(src, ctypes.c_void_p),
                                  ctypes.cast(dst, ctypes.c_void_p), int(count))
        return np.frombuffer(dst, dtype=np.float32).copy()
    info = lib.ggml_get_type_traits(int(ggml_type)).contents
    if not info.to_float:
        return None
    # 布局核对：字段偏移不对时这几项会读出别的东西 ⇒ 跳过而不是乱调指针。
    if str(info.type_name.decode("utf-8", "replace")) != ident:
        return None
    if int(info.blck_size) != int(entry.get("block_elements") or 1):
        return None
    if int(info.type_size) != int(entry.get("block_bytes") or 0):
        return None
    src = ctypes.create_string_buffer(bytes(raw), len(raw))
    dst = (ctypes.c_float * int(count))()
    info.to_float(ctypes.cast(src, ctypes.POINTER(ctypes.c_float)),
                  ctypes.cast(dst, ctypes.POINTER(ctypes.c_float)), int(count))
    return np.frombuffer(dst, dtype=np.float32).copy()


@pytest.mark.parametrize("fixture_name", FIXTURES)
def test_fixture_matches_the_independent_standard_reader(fixture_name):
    """与 llama.cpp 的标准读取器**逐位**一致（没给库路径就跳过）。"""
    if not os.environ.get("ATLAS_GGML_BASE_LIB", "").strip():
        pytest.skip("未设置 ATLAS_GGML_BASE_LIB：本机 llama.cpp 构建不在发布树里")
    path = _fixture_path(fixture_name)
    meta, tensors, data_start = gguf_quant.read_index(path)
    checked = 0
    for name in sorted(tensors):
        kind, dims, offset = tensors[name]
        count = 1
        for dim in dims:
            count *= int(dim)
        raw = _raw_payload(path, data_start, kind, dims, offset)
        values = _decode(path, data_start, tensors, name)
        reference = _reference_blocks(int(kind), raw, count)
        if reference is None:
            continue
        assert np.array_equal(values.ravel(order="F"), reference), (fixture_name, name)
        checked += 1
    assert checked > 0, fixture_name
