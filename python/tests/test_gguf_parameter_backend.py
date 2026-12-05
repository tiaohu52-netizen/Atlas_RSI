"""python/backends/gguf_parameter_backend.py -- Q8_0 读数与容器表的唯一解码器一致。

本文件**不重写** Q8_0 算式：按容器表登记的 ggml 标准块布局（缩放因子在块首）
造一段载荷，把后端 `_dequantize` 的读数与 `atlas_runtime.gguf_quant.decode_tensor`
逐值比较。多块张量也在矩阵内：单块能过不代表块循环是对的。
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from atlas_runtime import gguf_quant
from python.backends import gguf_parameter_backend as backend


def _standard_layout_q8_0(blocks):
    """按 gguf_container.json 的 q8_0 segments 造标准布局：块首是 fp16 缩放因子。"""
    entry = gguf_quant.lookup(8)
    assert int(entry["block_bytes"]) == 34
    assert [int(seg["offset"]) for seg in entry["segments"]] == [0, 2]
    scales = (1.0, 0.375, 1.25, 0.0625)
    raw = b""
    for index in range(blocks):
        codes = bytes((position * 11 + index * 7) % 251 + 1 for position in range(32))
        raw += struct.pack("<e", scales[index % len(scales)]) + codes
    return raw


@pytest.mark.parametrize("dims", [(32,), (64,), (64, 3), (32, 2)])
def test_backend_q8_0_readings_equal_the_canonical_decoder(tmp_path, dims):
    count = 1
    for dim in dims:
        count *= int(dim)
    blocks = count // 32
    path = tmp_path / "q8_0_standard.gguf"
    path.write_bytes(_standard_layout_q8_0(blocks))

    canonical = gguf_quant.decode_tensor(
        str(path), 0, {"ggml_type": 8, "dims": list(dims), "offset": 0})
    readings = backend._dequantize(str(path), 0, {"t": (8, list(dims), 0)}, "t")

    assert tuple(readings.shape) == tuple(dims)
    expected = canonical.reshape(-1, order="F").astype(np.float64)
    got = np.asarray(readings, dtype=np.float64).reshape(-1)
    assert np.array_equal(got, expected), (dims, got[:8], expected[:8])