"""GGUF codec 派发表与张量规格归一化。"""

from __future__ import annotations
from typing import Any, Dict, List, Mapping, Optional, Sequence
from .gguf_quant_codebooks import _decode_codebook, _decode_trit, _decode_trit_two_bit
from .gguf_quant_layout import (_decode_element, _decode_fp4_block, _decode_int8_affine,
                                 _decode_int8_block_scale, _decode_nibble_affine,
                                 _decode_range_two_bit, _decode_signed_two_bit,
                                 _decode_sign_bits)
from .gguf_quant_superblocks import _decode_superblock
from .gguf_quant_types import UnsupportedQuantFormat

_CODECS = {
    "element": _decode_element,
    "nibble_affine": _decode_nibble_affine,
    "int8_affine": _decode_int8_affine,
    "superblock": _decode_superblock,
    "codebook": _decode_codebook,
    "trit": _decode_trit,
    "trit_two_bit": _decode_trit_two_bit,
    "sign_bits": _decode_sign_bits,
    "signed_two_bit": _decode_signed_two_bit,
    "range_two_bit": _decode_range_two_bit,
    "int8_block_scale": _decode_int8_block_scale,
    "fp4_block": _decode_fp4_block,
}

def _normalize_spec(tensor_spec):
    """张量描述 => (类型号, 形状, 载荷偏移)。接受元组与字典两种写法。"""
    if isinstance(tensor_spec, Mapping):
        kind = None
        for key in ("ggml_type", "type", "kind"):
            if key in tensor_spec:
                kind = int(tensor_spec[key])
                break
        dims = None
        for key in ("dims", "shape", "ne"):
            if key in tensor_spec:
                dims = [int(value) for value in tensor_spec[key]]
                break
        offset = 0
        for key in ("offset", "data_offset", "tensor_offset"):
            if key in tensor_spec:
                offset = int(tensor_spec[key])
                break
        missing = []
        if kind is None:
            missing.append("ggml_type")
        if dims is None:
            missing.append("dims")
        if missing:
            raise UnsupportedQuantFormat(
                "张量描述缺 %s" % "、".join(missing), missing=missing)
        return kind, dims, offset
    if isinstance(tensor_spec, (tuple, list)) and len(tensor_spec) == 3:
        kind, dims, offset = tensor_spec
        return int(kind), [int(value) for value in dims], int(offset)
    raise UnsupportedQuantFormat(
        "看不懂的张量描述（要给 类型号/形状/偏移，或 (类型号, 形状, 偏移) 三元组）",
        missing=["tensor_spec"])
