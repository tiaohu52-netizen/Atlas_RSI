"""独立参照实现：W47 补齐的 GGUF 量化类型（纯 numpy，按 ggml 源码逐条转写）。

这里的解码器按 ggml 的块布局逐条转写（ggml/src/ggml-common.h 的 block_* 结构、
ggml/src/ggml-quants.c 的 dequantize_row_*），不复用生产解码器的任何辅助函数：
生产解码器按容器表选段并整块向量化，本模块按块布局逐元素展开，
两者逐元素比对就是布局与位序的交叉核对。
"""
from __future__ import annotations

import base64
from typing import Callable, Dict

import numpy as np

from atlas_runtime import data_tables

#: E2M1 格点表（ggml 的 kvalues_fp4：格点值是 E2M1 的两倍）。
KVALUES_FP4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.int8)

#: 类型号 => (块元素数, 每块字节数)。
LAYOUT: Dict[int, tuple] = {
    15: (256, 292),
    19: (256, 50),
    29: (256, 56),
    39: (32, 17),
    40: (64, 36),
    41: (128, 18),
    42: (64, 18),
    142: (128, 34),
    144: (64, 10),
    145: (128, 36),
}


def _blocks(raw: bytes, block_bytes: int) -> np.ndarray:
    count = len(raw) // block_bytes
    return np.frombuffer(raw, dtype=np.uint8).reshape(count, block_bytes)


def _f16(chunk: np.ndarray) -> np.float32:
    return np.frombuffer(chunk.tobytes(), dtype="<f2")[0].astype(np.float32)


def _f32(chunk: np.ndarray) -> np.float32:
    return np.frombuffer(chunk.tobytes(), dtype="<f4")[0].astype(np.float32)


def _iq1s_grid() -> np.ndarray:
    """格点表：2048 条 × 8 个 int8（容器表 quant_tables 的 iq1s_grid）。"""
    payload = data_tables.field("gguf_container", "quant_tables", "iq1s_grid", "data")
    blob = base64.b64decode(str(payload))
    return np.frombuffer(blob, dtype=np.uint8).reshape(2048, 8).view(np.int8)


def _e8m0_half(code: int) -> float:
    """E8M0（8 位指数）=> fp32：x<2 取 2^-128/2^-127，x>=2 取 2^(x-128)。"""
    if code < 2:
        return 2.0 ** (-128 + code)
    return 2.0 ** (code - 128)


def _ue4m3(code: int) -> float:
    """UE4M3（无符号 4 位指数、3 位尾数）=> fp32：再乘 0.5（与 E2M1 格点表同约定）。"""
    if code == 0 or code == 0x7F:
        return 0.0
    exponent = (code >> 3) & 0x0F
    mantissa = code & 0x07
    if exponent == 0:
        value = float(mantissa) * (2.0 ** -9)
    else:
        value = (1.0 + mantissa / 8.0) * (2.0 ** (exponent - 7))
    return value * 0.5


def decode_q8_K(raw: bytes) -> np.ndarray:
    """block_q8_K = {float d; int8 qs[256]; int16 bsums[16]}：值 = d * qs。"""
    blocks = _blocks(raw, 292)
    out = np.empty((blocks.shape[0], 256), dtype=np.float32)
    for index in range(blocks.shape[0]):
        d = _f32(blocks[index, 0:4])
        quants = np.frombuffer(blocks[index, 4:260].tobytes(), dtype=np.int8)
        out[index] = d * quants.astype(np.float32)
    return out.reshape(-1)


def decode_iq1_s(raw: bytes) -> np.ndarray:
    """block_iq1_s = {half d; uint8 qs[32]; uint16 qh[8]}：每 32 元素一组。"""
    blocks = _blocks(raw, 50)
    grid = _iq1s_grid()
    out = np.empty((blocks.shape[0], 256), dtype=np.float32)
    for index in range(blocks.shape[0]):
        d = _f16(blocks[index, 0:2])
        quants = blocks[index, 2:34]
        high = np.frombuffer(blocks[index, 34:50].tobytes(), dtype="<u2")
        for group in range(8):
            step = d * np.float32(2 * ((high[group] >> 12) & 7) + 1)
            delta = np.float32(-0.125 if (high[group] & 0x8000) else 0.125)
            for slot in range(4):
                index_bits = int(quants[group * 4 + slot]) | (((high[group] >> (3 * slot)) & 7) << 8)
                row = grid[index_bits]
                base = group * 32 + slot * 8
                out[index, base:base + 8] = step * (row.astype(np.float32) + delta)
    return out.reshape(-1)


def decode_iq1_m(raw: bytes) -> np.ndarray:
    """block_iq1_m = {uint8 qs[32]; uint8 qh[16]; uint8 scales[8]}：每 32 元素一组。"""
    blocks = _blocks(raw, 56)
    grid = _iq1s_grid()
    out = np.empty((blocks.shape[0], 256), dtype=np.float32)
    for index in range(blocks.shape[0]):
        quants = blocks[index, 0:32]
        high = blocks[index, 32:48]
        words = np.frombuffer(blocks[index, 48:56].tobytes(), dtype="<u2")
        packed = ((words[0] >> 12) | ((words[1] >> 8) & 0x00F0)
                  | ((words[2] >> 4) & 0x0F00) | (words[3] & 0xF000)).astype(np.uint16)
        d = np.frombuffer(np.array([packed], dtype=np.uint16).tobytes(),
                          dtype="<f2")[0].astype(np.float32)
        for group in range(8):
            word = words[group // 2]
            shift = 6 * (group % 2)
            first = d * np.float32(2 * ((word >> shift) & 7) + 1)
            second = d * np.float32(2 * ((word >> (shift + 3)) & 7) + 1)
            indices = [
                int(quants[group * 4 + 0]) | ((int(high[group * 2 + 0]) << 8) & 0x700),
                int(quants[group * 4 + 1]) | ((int(high[group * 2 + 0]) << 4) & 0x700),
                int(quants[group * 4 + 2]) | ((int(high[group * 2 + 1]) << 8) & 0x700),
                int(quants[group * 4 + 3]) | ((int(high[group * 2 + 1]) << 4) & 0x700),
            ]
            deltas = [
                np.float32(-0.125 if (int(high[group * 2 + 0]) & 0x08) else 0.125),
                np.float32(-0.125 if (int(high[group * 2 + 0]) & 0x80) else 0.125),
                np.float32(-0.125 if (int(high[group * 2 + 1]) & 0x08) else 0.125),
                np.float32(-0.125 if (int(high[group * 2 + 1]) & 0x80) else 0.125),
            ]
            for slot in range(4):
                row = grid[indices[slot]]
                step = first if slot < 2 else second
                base = group * 32 + slot * 8
                out[index, base:base + 8] = step * (row.astype(np.float32) + deltas[slot])
    return out.reshape(-1)


def decode_mxfp4(raw: bytes) -> np.ndarray:
    """block_mxfp4 = {uint8 e; uint8 qs[16]}：E8M0 共享指数 + E2M1 码。"""
    blocks = _blocks(raw, 17)
    out = np.empty((blocks.shape[0], 32), dtype=np.float32)
    for index in range(blocks.shape[0]):
        factor = np.float32(_e8m0_half(int(blocks[index, 0])))
        quants = blocks[index, 1:17]
        for j in range(16):
            byte = int(quants[j])
            out[index, j] = np.float32(KVALUES_FP4[byte & 0x0F]) * factor
            out[index, j + 16] = np.float32(KVALUES_FP4[byte >> 4]) * factor
    return out.reshape(-1)


def decode_nvfp4(raw: bytes) -> np.ndarray:
    """block_nvfp4 = {uint8 d[4]; uint8 qs[32]}：每 16 元素一个 UE4M3 缩放因子。"""
    blocks = _blocks(raw, 36)
    out = np.empty((blocks.shape[0], 64), dtype=np.float32)
    for index in range(blocks.shape[0]):
        quants = blocks[index, 4:36]
        for sub in range(4):
            factor = np.float32(_ue4m3(int(blocks[index, sub])))
            for j in range(8):
                byte = int(quants[sub * 8 + j])
                out[index, sub * 16 + j] = np.float32(KVALUES_FP4[byte & 0x0F]) * factor
                out[index, sub * 16 + 8 + j] = np.float32(KVALUES_FP4[byte >> 4]) * factor
    return out.reshape(-1)


def decode_sign_bits(raw: bytes, block_bytes: int, elements: int) -> np.ndarray:
    """1bit 符号位：位为 1 取 +d、为 0 取 -d（字节内低位在前）。"""
    blocks = _blocks(raw, block_bytes)
    out = np.empty((blocks.shape[0], elements), dtype=np.float32)
    for index in range(blocks.shape[0]):
        d = _f16(blocks[index, 0:2])
        quants = blocks[index, 2:block_bytes]
        for j in range(elements):
            bit = (int(quants[j // 8]) >> (j % 8)) & 1
            out[index, j] = d if bit else -d
    return out.reshape(-1)


def decode_signed_two_bit(raw: bytes, block_bytes: int, elements: int) -> np.ndarray:
    """2bit 码：码 0/1/2/3 对应 -d/0/+d/+2d（字节内低位在前）。"""
    blocks = _blocks(raw, block_bytes)
    out = np.empty((blocks.shape[0], elements), dtype=np.float32)
    for index in range(blocks.shape[0]):
        d = _f16(blocks[index, 0:2])
        quants = blocks[index, 2:block_bytes]
        for j in range(elements):
            code = (int(quants[j // 4]) >> ((j % 4) * 2)) & 0x03
            out[index, j] = np.float32(code - 1) * d
    return out.reshape(-1)


def decode_range_two_bit(raw: bytes) -> np.ndarray:
    """2bit 区间码：值 = 起点 m + 码 * 步长 d。"""
    blocks = _blocks(raw, 36)
    out = np.empty((blocks.shape[0], 128), dtype=np.float32)
    for index in range(blocks.shape[0]):
        step = _f16(blocks[index, 0:2])
        start = _f16(blocks[index, 2:4])
        quants = blocks[index, 4:36]
        for j in range(128):
            code = (int(quants[j // 4]) >> ((j % 4) * 2)) & 0x03
            out[index, j] = start + np.float32(code) * step
    return out.reshape(-1)


DECODERS: Dict[int, Callable[[bytes], np.ndarray]] = {
    15: decode_q8_K,
    19: decode_iq1_s,
    29: decode_iq1_m,
    39: decode_mxfp4,
    40: decode_nvfp4,
    41: lambda raw: decode_sign_bits(raw, 18, 128),
    42: lambda raw: decode_signed_two_bit(raw, 18, 64),
    142: lambda raw: decode_signed_two_bit(raw, 34, 128),
    144: lambda raw: decode_sign_bits(raw, 10, 64),
    145: decode_range_two_bit,
}


def decode(ggml_type: int, raw: bytes) -> np.ndarray:
    """按 ggml 块布局把一块（或多块）载荷解成 float32。"""
    return DECODERS[int(ggml_type)](bytes(raw))
