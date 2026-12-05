"""atlas_runtime.gguf_quant -- GGUF 量化张量解码器。

格式事实在数据表里：类型号、块元素数、每块字节布局（段的 role/offset/bytes/
struct_code）、缩放因子位置、码本常量表，全在
atlas_runtime/data/gguf_container.json。本模块不持有任何类型名字面量：
算法按表里的 codec 与段参数选择，类型名/类型号只从表里取。

纪律：
  * 缺格式事实 => UnsupportedQuantFormat（结构化：说明缺哪条），
    不静默回落成定宽类型、不返回随机值；
  * 数值一律 float32，与参照实现（llama.cpp 的 dequantize_row_*）逐步一致；
  * 整个载荷一次解码（按块向量化），块数很大时也不逐块跑 Python；
  * 导入期不碰 numpy / torch（重依赖在使用处导入）。
"""

from __future__ import annotations

import base64
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence
from atlas_runtime import data_tables

from . import gguf_quant_types as _gguf_quant_types
from . import gguf_quant_layout as _gguf_quant_layout
from . import gguf_quant_superblocks as _gguf_quant_superblocks
from . import gguf_quant_codebooks as _gguf_quant_codebooks
from . import gguf_quant_codec as _gguf_quant_codec

CONTAINER_TABLE = _gguf_quant_types.CONTAINER_TABLE
UnsupportedQuantFormat = _gguf_quant_types.UnsupportedQuantFormat
registered_types = _gguf_quant_types.registered_types
lookup = _gguf_quant_types.lookup
_numpy = _gguf_quant_layout._numpy
_segment = _gguf_quant_layout._segment
_has_segment = _gguf_quant_layout._has_segment
_blocks = _gguf_quant_layout._blocks
_seg_bytes = _gguf_quant_layout._seg_bytes
_seg_u8 = _gguf_quant_layout._seg_u8
_seg_i8 = _gguf_quant_layout._seg_i8
_seg_fp16 = _gguf_quant_layout._seg_fp16
_seg_u16 = _gguf_quant_layout._seg_u16
_read_payload = _gguf_quant_layout._read_payload
_TABLE_CACHE = _gguf_quant_layout._TABLE_CACHE
_table_bytes = _gguf_quant_layout._table_bytes
_table_values = _gguf_quant_layout._table_values
_grid_rows = _gguf_quant_layout._grid_rows
_scale_rule = _gguf_quant_layout._scale_rule
_decode_element = _gguf_quant_layout._decode_element
_decode_nibble_affine = _gguf_quant_layout._decode_nibble_affine
_decode_int8_affine = _gguf_quant_layout._decode_int8_affine
_scale_min_k4 = _gguf_quant_layout._scale_min_k4
_seg_fp32 = _gguf_quant_layout._seg_fp32
_e8m0_half = _gguf_quant_layout._e8m0_half
_ue4m3_scale = _gguf_quant_layout._ue4m3_scale
_decode_sign_bits = _gguf_quant_layout._decode_sign_bits
_decode_signed_two_bit = _gguf_quant_layout._decode_signed_two_bit
_decode_range_two_bit = _gguf_quant_layout._decode_range_two_bit
_decode_int8_block_scale = _gguf_quant_layout._decode_int8_block_scale
_decode_fp4_block = _gguf_quant_layout._decode_fp4_block
_super_2bit = _gguf_quant_superblocks._super_2bit
_super_3bit = _gguf_quant_superblocks._super_3bit
_super_4bit = _gguf_quant_superblocks._super_4bit
_super_5bit = _gguf_quant_superblocks._super_5bit
_super_6bit = _gguf_quant_superblocks._super_6bit
_SUPER_DECODERS = _gguf_quant_superblocks._SUPER_DECODERS
_decode_superblock = _gguf_quant_superblocks._decode_superblock
_codebook_facts = _gguf_quant_codebooks._codebook_facts
_mask_bytes = _gguf_quant_codebooks._mask_bytes
_cb_aux_word_split = _gguf_quant_codebooks._cb_aux_word_split
_cb_word_bit_split = _gguf_quant_codebooks._cb_word_bit_split
_cb_byte_high_split = _gguf_quant_codebooks._cb_byte_high_split
_cb_byte_pair_aux = _gguf_quant_codebooks._cb_byte_pair_aux
_cb_byte_pair_scales = _gguf_quant_codebooks._cb_byte_pair_scales
_cb_kvalues_block_scale = _gguf_quant_codebooks._cb_kvalues_block_scale
_cb_kvalues_group_scale = _gguf_quant_codebooks._cb_kvalues_group_scale
_CODEBOOK_DECODERS = _gguf_quant_codebooks._CODEBOOK_DECODERS
_decode_codebook = _gguf_quant_codebooks._decode_codebook
_trit_pieces = _gguf_quant_codebooks._trit_pieces
_decode_trit = _gguf_quant_codebooks._decode_trit
_decode_trit_two_bit = _gguf_quant_codebooks._decode_trit_two_bit
_grid_rows_signed = _gguf_quant_codebooks._grid_rows_signed
_cb_iq1s_grid = _gguf_quant_codebooks._cb_iq1s_grid
_cb_iq1m_grid = _gguf_quant_codebooks._cb_iq1m_grid
_CODECS = _gguf_quant_codec._CODECS
_normalize_spec = _gguf_quant_codec._normalize_spec

def supports(ggml_type: int) -> bool:
    """这个类型号能不能解（表里登记且有对应解码器）。"""
    try:
        entry = lookup(ggml_type)
    except UnsupportedQuantFormat:
        return False
    return str(entry.get("codec") or "") in _CODECS

def read_index(path: str):
    """读容器索引：(metadata, tensors{name:(kind, dims, offset)}, data_start)。"""
    from .weights import read_gguf_index
    return read_gguf_index(path)

def decode_tensor(path: str, data_start: int, tensor_spec):
    """把一个张量的载荷解成 float32 数组。

    path 是 GGUF 文件；data_start 是数据段起点；tensor_spec 给出
    类型号、形状与载荷偏移（元组或字典都收）。返回的数组形状就是张量形状，
    **第一轴最快变化**（与 GGUF 的 ne[0] 最快一致）：元素 [i0, i1, ...]
    取的是载荷里的第 i0 + ne0*i1 + ne0*ne1*i2 个值。
    """
    np = _numpy()
    kind, dims, offset = _normalize_spec(tensor_spec)
    entry = lookup(kind)
    codec = str(entry.get("codec") or "")
    decoder = _CODECS.get(codec)
    if decoder is None:
        raise UnsupportedQuantFormat(
            "容器表登记的 codec %r 没有对应解码器" % codec, ggml_type=kind,
            missing=["decoder:%s" % codec])
    block = int(entry["block_elements"])
    count = 1
    for dim in dims:
        count *= int(dim)
    if count % block:
        raise UnsupportedQuantFormat(
            "该类型每块 %d 个元素，张量有 %d 个（不是块长的整数倍）" % (block, count),
            ggml_type=kind, missing=["dims multiple of block_elements"])
    block_bytes = int(entry["block_bytes"])
    raw = _read_payload(path, data_start, offset, (count // block) * block_bytes)
    values = np.asarray(decoder(entry, raw), dtype=np.float32)
    if values.size != count:
        raise UnsupportedQuantFormat(
            "解码得到 %d 个值，张量声明 %d 个（块布局与形状对不上）" % (values.size, count),
            ggml_type=kind, missing=["segments consistent with dims"])
    # ggml 的载荷按 ne 序存放：**ne[0] 最快**。Fortran 序 reshape 恰好是这个
    # 下标顺序（out[i0, i1, ...] = flat[i0 + ne0*i1 + ...]）；numpy 的 C 序
    # reshape 会把最后一轴当成最快轴，那是反的。
    return values.reshape(dims, order="F")
