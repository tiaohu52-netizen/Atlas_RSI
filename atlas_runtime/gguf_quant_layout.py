"""GGUF 段布局读取：索引、段字节与基本量化元素解码。"""

from __future__ import annotations
import base64
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence
from atlas_runtime import data_tables
from .gguf_quant_types import CONTAINER_TABLE, UnsupportedQuantFormat

def _numpy():
    import numpy
    return numpy

def _segment(entry: Mapping[str, Any], role: str) -> Dict[str, Any]:
    """按 role 取该类型某一段的字节布局事实；缺 => 结构化异常。"""
    for seg in entry.get("segments", []):
        if str(seg.get("role")) == role:
            return dict(seg)
    raise UnsupportedQuantFormat(
        "容器表里该类型的 segments 缺 %r 段（解码需要它的偏移与宽度）" % role,
        ggml_type=entry.get("ggml_type"),
        missing=["segments.%s" % role])

def _has_segment(entry: Mapping[str, Any], role: str) -> bool:
    return any(str(seg.get("role")) == role for seg in entry.get("segments", []))

def _blocks(entry: Mapping[str, Any], raw: bytes):
    """把载荷看成 (块数, 每块字节) 的表。"""
    np = _numpy()
    block_bytes = int(entry["block_bytes"])
    count = len(raw) // block_bytes
    return np.frombuffer(raw, dtype=np.uint8).reshape(count, block_bytes)

def _seg_bytes(entry: Mapping[str, Any], blk, role: str):
    """取某一段的原始字节（每块一行）。"""
    seg = _segment(entry, role)
    offset = int(seg["offset"])
    width = int(seg["bytes"])
    return blk[:, offset:offset + width]

def _seg_u8(entry: Mapping[str, Any], blk, role: str):
    return _seg_bytes(entry, blk, role)

def _seg_i8(entry: Mapping[str, Any], blk, role: str):
    np = _numpy()
    raw = np.ascontiguousarray(_seg_bytes(entry, blk, role))
    return np.frombuffer(raw.tobytes(), dtype=np.int8).reshape(raw.shape[0], -1)

def _seg_fp16(entry: Mapping[str, Any], blk, role: str):
    """取某一段里的半精度浮点（每块一列）。"""
    np = _numpy()
    seg = _segment(entry, role)
    code = str(seg.get("struct_code") or "e")
    raw = np.ascontiguousarray(_seg_bytes(entry, blk, role))
    values = np.frombuffer(raw.tobytes(), dtype=np.dtype("<" + code))
    return values.reshape(raw.shape[0], -1)

def _seg_u16(entry: Mapping[str, Any], blk, role: str):
    np = _numpy()
    raw = np.ascontiguousarray(_seg_bytes(entry, blk, role))
    return np.frombuffer(raw.tobytes(), dtype="<u2").reshape(raw.shape[0], -1)

def _read_payload(path: str, start: int, offset: int, nbytes: int) -> bytes:
    start = int(start)
    offset = int(offset)
    nbytes = int(nbytes)
    if start < 0 or offset < 0 or nbytes < 0:
        raise ValueError("GGUF payload bounds must be non-negative")
    size = os.path.getsize(path)
    begin = start + offset
    end = begin + nbytes
    if begin > size or end > size:
        raise ValueError("GGUF tensor payload outside file bounds")
    with open(path, "rb") as handle:
        handle.seek(begin)
        data = handle.read(nbytes)
    if len(data) != nbytes:
        raise ValueError("GGUF tensor payload truncated: expected %d bytes, got %d"
                         % (nbytes, len(data)))
    return data

_TABLE_CACHE: Dict[str, Any] = {}

def _table_bytes(name: str):
    """码本/符号常量表（base64 小端）=> uint8 视图。"""
    np = _numpy()
    cached = _TABLE_CACHE.get(name)
    if cached is None:
        payload = data_tables.field(CONTAINER_TABLE, "quant_tables", str(name), "data")
        cached = np.frombuffer(base64.b64decode(str(payload)), dtype=np.uint8)
        _TABLE_CACHE[name] = cached
    return cached

def _table_values(name: str, dtype: str):
    np = _numpy()
    payload = data_tables.field(CONTAINER_TABLE, "quant_tables", str(name), "data")
    return np.frombuffer(base64.b64decode(str(payload)), dtype="<" + str(dtype))

def _grid_rows(facts: Mapping[str, Any]):
    """码本表 => (条目数, 每条字节) 的视图。"""
    entry_bytes = int(facts["grid_entry_bytes"])
    table = _table_bytes(str(facts["grid_table"]))
    if len(table) % entry_bytes:
        raise UnsupportedQuantFormat(
            "码本表长度 %d 不是每条 %d 字节的整数倍" % (len(table), entry_bytes),
            missing=["codebook.grid_table"])
    return table.reshape(-1, entry_bytes)

def _scale_rule(rule: Mapping[str, Any], scale, value):
    """块内缩放：d * (offset + factor*值) * scale（系数全在表里）。"""
    np = _numpy()
    offset = np.float32(rule["offset"])
    factor = np.float32(rule["factor"])
    tail = np.float32(rule["scale"])
    return scale * (offset + factor * np.float32(value)) * tail

def _decode_element(entry: Mapping[str, Any], raw: bytes):
    np = _numpy()
    seg = _segment(entry, "values")
    code = str(seg.get("struct_code") or "")
    if not code:
        raise UnsupportedQuantFormat(
            "段 'values' 没声明 struct_code", ggml_type=entry.get("ggml_type"),
            missing=["segments.values.struct_code"])
    values = np.frombuffer(raw, dtype=np.dtype("<" + code))
    shift = seg.get("left_shift")
    if shift:
        # 高位左移后按 float32 读（bfloat16 这类位型元素）
        values = (values.astype(np.uint32) << int(shift)).view(np.float32)
    else:
        values = values.astype(np.float32)
    return values

def _decode_nibble_affine(entry: Mapping[str, Any], raw: bytes):
    np = _numpy()
    blk = _blocks(entry, raw)
    scale = _seg_fp16(entry, blk, "scale")[:, 0]
    codes = _seg_u8(entry, blk, "codes")
    # 码序：前一半取低 nibble，后一半取高 nibble（与参照实现一致）
    packed = np.concatenate([(codes & 0x0F).astype(np.int16),
                             (codes >> 4).astype(np.int16)], axis=1)
    if int(entry["code_bits"]) > 4:
        facts = entry.get("high_bit_plane") or {}
        group_size = int(facts.get("group_size", 0))
        offsets = [int(v) for v in (facts.get("group_offsets") or [])]
        position = int(facts.get("code_bit_position", int(entry["code_bits"]) - 1))
        if group_size <= 0 or not offsets:
            raise UnsupportedQuantFormat(
                "高位平面缺 group_size / group_offsets",
                ggml_type=entry.get("ggml_type"),
                missing=["high_bit_plane.group_size", "high_bit_plane.group_offsets"])
        word_bytes = int(facts.get("word_bits", 32)) // 8
        plane_bytes = _seg_u8(entry, blk, "high_bits")
        plane = np.zeros(plane_bytes.shape[0], dtype=np.uint32)
        for index in range(min(word_bytes, plane_bytes.shape[1])):
            plane |= plane_bytes[:, index].astype(np.uint32) << (8 * index)
        for index, offset in enumerate(offsets):
            bits = (plane[:, None] >> (offset + np.arange(group_size, dtype=np.uint32))) & 1
            packed[:, index * group_size:(index + 1) * group_size] |= bits.astype(np.int16) << position
    bias = np.float32(entry["code_bias"])
    values = scale[:, None] * (packed.astype(np.float32) + bias)
    if _has_segment(entry, "min"):
        values = values + _seg_fp16(entry, blk, "min")[:, 0][:, None]
    return values.reshape(-1)

def _decode_int8_affine(entry: Mapping[str, Any], raw: bytes):
    np = _numpy()
    blk = _blocks(entry, raw)
    scale = _seg_fp16(entry, blk, "scale")[:, 0]
    codes = _seg_i8(entry, blk, "codes")
    return (scale[:, None] * codes.astype(np.float32)).reshape(-1)

def _scale_min_k4(scales, index: int):
    """6bit 打包的 scale/min 对（前 4 组的低半在前 4 字节，高 4 组在后 4 字节）。"""
    if index < 4:
        return scales[:, index] & 63, scales[:, index + 4] & 63
    return ((scales[:, index + 4] & 0x0F) | ((scales[:, index - 4] >> 6) << 4),
            (scales[:, index + 4] >> 4) | ((scales[:, index] >> 6) << 4))

def _seg_fp32(entry: Mapping[str, Any], blk, role: str):
    """取某一段里的单精度浮点（每块一列）。"""
    np = _numpy()
    raw = np.ascontiguousarray(_seg_bytes(entry, blk, role))
    values = np.frombuffer(raw.tobytes(), dtype="<f4")
    return values.reshape(raw.shape[0], -1)

def _e8m0_half(values):
    """E8M0（8 位指数、无尾数）=> fp32：x<2 取 2^-128/2^-127，x>=2 取 2^(x-128)。"""
    np = _numpy()
    exponent = values.astype(np.int64)
    bits = np.where(exponent < 2,
                    np.int64(0x00200000) << exponent,
                    (exponent - 1) << np.int64(23)).astype(np.uint32)
    return bits.view(np.float32)

def _ue4m3_scale(values):
    """UE4M3（无符号 4 位指数、3 位尾数）=> fp32：再乘 0.5，与 E2M1 格点表同约定。"""
    np = _numpy()
    code = values.astype(np.int32)
    exponent = (code >> 3) & 0x0F
    mantissa = code & 0x07
    normal = np.ldexp(1.0 + mantissa.astype(np.float64) * np.float64(0.125),
                      (exponent - 7).astype(np.int32))
    subnormal = np.ldexp(mantissa.astype(np.float64), np.int32(-9))
    raw = np.where(exponent == 0, subnormal, normal)
    raw = np.where((code == 0) | (code == 0x7F), np.float64(0.0), raw)
    return (raw * np.float64(0.5)).astype(np.float32)

def _decode_sign_bits(entry: Mapping[str, Any], raw: bytes):
    """1bit 符号位（字节内低位在前）：位为 1 取 +scale、为 0 取 -scale。"""
    np = _numpy()
    blk = _blocks(entry, raw)
    scale = _seg_fp16(entry, blk, "scale")[:, 0]
    codes = _seg_u8(entry, blk, "codes")
    bits = np.unpackbits(codes, axis=1, bitorder="little")
    signs = np.where(bits.astype(bool), np.float32(1.0), np.float32(-1.0))
    return (scale[:, None] * signs.astype(np.float32)).reshape(-1)

def _two_bit_codes(entry: Mapping[str, Any], blk):
    """2bit 码（字节内低位在前）：元素 j 取字节 j//4 的第 (j%4)*2 位起。"""
    np = _numpy()
    codes = _seg_u8(entry, blk, "codes")
    packed = np.empty((blk.shape[0], codes.shape[1] * 4), dtype=np.int16)
    for shift in range(4):
        packed[:, shift::4] = ((codes >> (2 * shift)) & 0x03).astype(np.int16)
    return packed

def _decode_signed_two_bit(entry: Mapping[str, Any], raw: bytes):
    """2bit 码：值 = scale * (码 - 1)。"""
    np = _numpy()
    blk = _blocks(entry, raw)
    scale = _seg_fp16(entry, blk, "scale")[:, 0]
    codes = _two_bit_codes(entry, blk)
    values = (scale[:, None] * (codes.astype(np.float32) - np.float32(1.0))).astype(np.float32)
    return values.reshape(-1)

def _decode_range_two_bit(entry: Mapping[str, Any], raw: bytes):
    """2bit 区间码：值 = 起点 + 码 * 步长。"""
    np = _numpy()
    blk = _blocks(entry, raw)
    scale = _seg_fp16(entry, blk, "scale")[:, 0]
    offset = _seg_fp16(entry, blk, "offset")[:, 0]
    codes = _two_bit_codes(entry, blk)
    values = (offset[:, None] + scale[:, None] * codes.astype(np.float32)).astype(np.float32)
    return values.reshape(-1)

def _decode_int8_block_scale(entry: Mapping[str, Any], raw: bytes):
    """块内 fp32 缩放因子 + int8 码：值 = scale * 码。"""
    np = _numpy()
    blk = _blocks(entry, raw)
    scale = _seg_fp32(entry, blk, "scale")[:, 0]
    codes = _seg_i8(entry, blk, "codes")
    return (scale[:, None] * codes.astype(np.float32)).reshape(-1)

def _decode_fp4_block(entry: Mapping[str, Any], raw: bytes):
    """FP4：E2M1 格点表 + 每子块一个共享指数缩放因子；子块内低半字节在前、高半字节在后。"""
    np = _numpy()
    blk = _blocks(entry, raw)
    facts = entry.get("fp4") or {}
    if "kvalues_table" not in facts:
        raise UnsupportedQuantFormat(
            "FP4 型条目缺 fp4.kvalues_table", ggml_type=entry.get("ggml_type"),
            missing=["fp4.kvalues_table"])
    table = _table_values(str(facts["kvalues_table"]), "i1")
    scales = _seg_u8(entry, blk, "scale")
    codes = _seg_u8(entry, blk, "codes")
    sub_count = int(facts.get("sub_count", 0))
    sub_elements = int(facts.get("sub_elements", 0))
    scale_format = str(facts.get("scale_format") or "")
    if sub_count <= 0 or sub_elements <= 0 or sub_elements % 2:
        raise UnsupportedQuantFormat(
            "FP4 型条目的 fp4.sub_count / fp4.sub_elements 不成块",
            ggml_type=entry.get("ggml_type"),
            missing=["fp4.sub_count", "fp4.sub_elements"])
    half = sub_elements // 2
    out = np.empty((blk.shape[0], sub_count * sub_elements), dtype=np.float32)
    for sub in range(sub_count):
        if scale_format == "e8m0":
            factor = _e8m0_half(scales[:, sub])
        elif scale_format == "ue4m3":
            factor = _ue4m3_scale(scales[:, sub])
        else:
            raise UnsupportedQuantFormat(
                "FP4 型条目的 fp4.scale_format %r 没有对应解码器" % scale_format,
                ggml_type=entry.get("ggml_type"),
                missing=["decoder:fp4.%s" % scale_format])
        chunk = codes[:, sub * half:(sub + 1) * half]
        low = table[(chunk & 0x0F).astype(np.int8)].astype(np.float32)
        high = table[(chunk >> 4).astype(np.int8)].astype(np.float32)
        base = sub * sub_elements
        out[:, base:base + half] = low * factor[:, None]
        out[:, base + half:base + sub_elements] = high * factor[:, None]
    return out.reshape(-1)
