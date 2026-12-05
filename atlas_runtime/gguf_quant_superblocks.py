"""GGUF 超块量化解码（2/3/4/5/6 bit）。"""

from __future__ import annotations
from typing import Any, Dict, List, Mapping, Optional, Sequence
from .gguf_quant_layout import _blocks, _numpy, _scale_min_k4, _seg_fp16, _seg_i8, _seg_u8
from .gguf_quant_types import UnsupportedQuantFormat

def _super_2bit(entry: Mapping[str, Any], raw: bytes):
    np = _numpy()
    blk = _blocks(entry, raw)
    scale = _seg_fp16(entry, blk, "scale")[:, 0]
    minimum = _seg_fp16(entry, blk, "min")[:, 0]
    scales = _seg_u8(entry, blk, "scales")
    codes = _seg_u8(entry, blk, "codes")
    out = np.empty((blk.shape[0], 256), dtype=np.float32)
    scale_index = 0
    code_index = 0
    for half in range(2):
        shift = 0
        for group in range(4):
            base = half * 128 + group * 32
            packed = scales[:, scale_index]
            scale_index += 1
            step = scale * (packed & 0x0F).astype(np.float32)
            bias = minimum * (packed >> 4).astype(np.float32)
            chunk = (codes[:, code_index:code_index + 16] >> shift) & 3
            out[:, base:base + 16] = step[:, None] * chunk.astype(np.float32) - bias[:, None]
            packed = scales[:, scale_index]
            scale_index += 1
            step = scale * (packed & 0x0F).astype(np.float32)
            bias = minimum * (packed >> 4).astype(np.float32)
            chunk = (codes[:, code_index + 16:code_index + 32] >> shift) & 3
            out[:, base + 16:base + 32] = step[:, None] * chunk.astype(np.float32) - bias[:, None]
            shift += 2
        code_index += 32
    return out.reshape(-1)

def _super_3bit(entry: Mapping[str, Any], raw: bytes):
    np = _numpy()
    blk = _blocks(entry, raw)
    scale = _seg_fp16(entry, blk, "scale")[:, 0]
    packed_scales = _seg_u8(entry, blk, "scales")
    if packed_scales.shape[1] != 12:
        raise UnsupportedQuantFormat(
            "3bit 超块的 scale 段不是 12 字节", ggml_type=entry.get("ggml_type"),
            missing=["segments.scales.bytes"])
    words = np.frombuffer(np.ascontiguousarray(packed_scales).tobytes(),
                          dtype="<u4").reshape(blk.shape[0], 3)
    mask_low = np.uint32(0x0F0F0F0F)
    mask_high = np.uint32(0x03030303)
    spare = words[:, 2]
    parts = np.stack([
        (words[:, 0] & mask_low) | (((spare >> 0) & mask_high) << 4),
        (words[:, 1] & mask_low) | (((spare >> 2) & mask_high) << 4),
        ((words[:, 0] >> 4) & mask_low) | (((spare >> 4) & mask_high) << 4),
        ((words[:, 1] >> 4) & mask_low) | (((spare >> 6) & mask_high) << 4),
    ], axis=1).astype("<u4")
    scales = np.frombuffer(parts.tobytes(), dtype=np.int8).reshape(blk.shape[0], 16)
    codes = _seg_u8(entry, blk, "codes")
    hmask = _seg_u8(entry, blk, "hmask")
    out = np.empty((blk.shape[0], 256), dtype=np.float32)
    scale_index = 0
    code_index = 0
    for half in range(2):
        shift = 0
        for group in range(4):
            base = half * 128 + group * 32
            bit = 1 << (group + 4 * half)
            step = scale * (scales[:, scale_index].astype(np.float32) - np.float32(32))
            scale_index += 1
            chunk = ((codes[:, code_index:code_index + 16] >> shift) & 3).astype(np.int16)
            mask = np.where((hmask[:, 0:16] & bit) != 0, 0, 4)
            out[:, base:base + 16] = step[:, None] * (chunk - mask).astype(np.float32)
            step = scale * (scales[:, scale_index].astype(np.float32) - np.float32(32))
            scale_index += 1
            chunk = ((codes[:, code_index + 16:code_index + 32] >> shift) & 3).astype(np.int16)
            mask = np.where((hmask[:, 16:32] & bit) != 0, 0, 4)
            out[:, base + 16:base + 32] = step[:, None] * (chunk - mask).astype(np.float32)
            shift += 2
        code_index += 32
    return out.reshape(-1)

def _super_4bit(entry: Mapping[str, Any], raw: bytes):
    np = _numpy()
    blk = _blocks(entry, raw)
    scale = _seg_fp16(entry, blk, "scale")[:, 0]
    minimum = _seg_fp16(entry, blk, "min")[:, 0]
    scales = _seg_u8(entry, blk, "scales")
    codes = _seg_u8(entry, blk, "codes")
    out = np.empty((blk.shape[0], 256), dtype=np.float32)
    scale_index = 0
    for group in range(4):
        base = group * 64
        packed_scale, packed_min = _scale_min_k4(scales, scale_index)
        scale_index += 1
        step = scale * packed_scale.astype(np.float32)
        bias = minimum * packed_min.astype(np.float32)
        chunk = codes[:, group * 32:group * 32 + 32]
        out[:, base:base + 32] = step[:, None] * (chunk & 0x0F).astype(np.float32) - bias[:, None]
        packed_scale, packed_min = _scale_min_k4(scales, scale_index)
        scale_index += 1
        step = scale * packed_scale.astype(np.float32)
        bias = minimum * packed_min.astype(np.float32)
        out[:, base + 32:base + 64] = step[:, None] * (chunk >> 4).astype(np.float32) - bias[:, None]
    return out.reshape(-1)

def _super_5bit(entry: Mapping[str, Any], raw: bytes):
    np = _numpy()
    blk = _blocks(entry, raw)
    scale = _seg_fp16(entry, blk, "scale")[:, 0]
    minimum = _seg_fp16(entry, blk, "min")[:, 0]
    scales = _seg_u8(entry, blk, "scales")
    high = _seg_u8(entry, blk, "high_bits")
    codes = _seg_u8(entry, blk, "codes")
    out = np.empty((blk.shape[0], 256), dtype=np.float32)
    scale_index = 0
    low_bit = 1
    high_bit = 2
    for group in range(4):
        base = group * 64
        packed_scale, packed_min = _scale_min_k4(scales, scale_index)
        scale_index += 1
        step = scale * packed_scale.astype(np.float32)
        bias = minimum * packed_min.astype(np.float32)
        chunk = codes[:, group * 32:group * 32 + 32]
        # qh 是每块 32 字节：第 g 组用同一段字节，靠 u1/u2 的位掩码区分组
        plane = high[:, 0:32]
        extra = np.where((plane & low_bit) != 0, 16, 0)
        out[:, base:base + 32] = step[:, None] * ((chunk & 0x0F).astype(np.int16) + extra).astype(np.float32) - bias[:, None]
        packed_scale, packed_min = _scale_min_k4(scales, scale_index)
        scale_index += 1
        step = scale * packed_scale.astype(np.float32)
        bias = minimum * packed_min.astype(np.float32)
        extra = np.where((plane & high_bit) != 0, 16, 0)
        out[:, base + 32:base + 64] = step[:, None] * ((chunk >> 4).astype(np.int16) + extra).astype(np.float32) - bias[:, None]
        low_bit <<= 2
        high_bit <<= 2
    return out.reshape(-1)

def _super_6bit(entry: Mapping[str, Any], raw: bytes):
    np = _numpy()
    blk = _blocks(entry, raw)
    scale = _seg_fp16(entry, blk, "scale")[:, 0]
    low = _seg_u8(entry, blk, "codes_low")
    high = _seg_u8(entry, blk, "codes_high")
    scales = _seg_i8(entry, blk, "scales")
    out = np.empty((blk.shape[0], 256), dtype=np.float32)
    for half in range(2):
        base = half * 128
        low_half = low[:, half * 64:(half + 1) * 64]
        high_half = high[:, half * 32:(half + 1) * 32]
        scale_half = scales[:, half * 8:(half + 1) * 8]
        for index in range(32):
            group = index // 16
            code_a = ((low_half[:, index] & 0x0F) | (((high_half[:, index] >> 0) & 3) << 4)).astype(np.int16) - 32
            code_b = ((low_half[:, index + 32] & 0x0F) | (((high_half[:, index] >> 2) & 3) << 4)).astype(np.int16) - 32
            code_c = ((low_half[:, index] >> 4) | (((high_half[:, index] >> 4) & 3) << 4)).astype(np.int16) - 32
            code_d = ((low_half[:, index + 32] >> 4) | (((high_half[:, index] >> 6) & 3) << 4)).astype(np.int16) - 32
            out[:, base + index] = scale * scale_half[:, group + 0].astype(np.float32) * code_a.astype(np.float32)
            out[:, base + index + 32] = scale * scale_half[:, group + 2].astype(np.float32) * code_b.astype(np.float32)
            out[:, base + index + 64] = scale * scale_half[:, group + 4].astype(np.float32) * code_c.astype(np.float32)
            out[:, base + index + 96] = scale * scale_half[:, group + 6].astype(np.float32) * code_d.astype(np.float32)
    return out.reshape(-1)

_SUPER_DECODERS = {2: _super_2bit, 3: _super_3bit, 4: _super_4bit,
                   5: _super_5bit, 6: _super_6bit}

def _decode_superblock(entry: Mapping[str, Any], raw: bytes):
    bits = int(entry["code_bits"])
    decoder = _SUPER_DECODERS.get(bits)
    if decoder is None:
        raise UnsupportedQuantFormat(
            "超块码宽 %d 没有对应解码器" % bits, ggml_type=entry.get("ggml_type"),
            missing=["decoder:superblock.%dbit" % bits])
    return decoder(entry, raw)
