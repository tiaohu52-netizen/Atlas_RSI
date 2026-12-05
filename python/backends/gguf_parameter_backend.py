#!/usr/bin/env python3
"""GGUF parameter/vector 后端实现（用 Atlas 自己的容器读取器，不引第三方 GGUF 库）。

**它不是进程入口**（PY-8）：唯一入口是 ``python/atlas_worker.py``；``atlas backend run``
按 manifest 的 ``transport.command`` 起 worker，worker 再按本模块声明的 quantity 调到这里。

`atlas_runtime.weights.read_gguf_index` 给出张量名、维度、量化类型与数据偏移；
本模块只读字节并**解码**明确支持的类型（F32/F16/BF16/Q8_0）。其它类型报
``unsupported_quant_type=<kind>``（是 error，不是 ``needs_backend``）：缺解码器是实现缺口，
不是模型/后端能力缺口。

**统计量在 Rust 算**（PY-1）：‖参数族‖ 与行向量的余弦都是 L2 ⇒ 点名公式
（`slice_norm` / `slice_cos`）交给唯一的 ``atlas`` 二进制求值；Python 只做「读到什么字节」。
需要内联的元素数超过上限时如实报错并说明缺的组件（把上百 GB 的权重塞进计算文档不是口径）。

张量名与 frame 都来自请求（请求由模型自己的 declaration 构造）；
这里没有层号、也没有张量路径字面量（PY-5）。
"""
from __future__ import annotations

import math
import os
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

#: GGUF 容器元数据里「层数」键的后缀 —— 这是**容器格式规范**的键名（外部事实），
#: 不是模型内部模块名；架构前缀由文件自己声明的 architecture 拼出来。
GGUF_ARCHITECTURE_KEY = "general.architecture"
GGUF_NAME_KEYS = ("general.name", "general.basename")
GGUF_LAYER_COUNT_SUFFIX = "block_count"

#: 解码支持的 GGUF 张量类型 kind ⇒ 名字（只用于把「不支持」说清楚）。
KIND_NAMES = {
    0: "F32",
    1: "F16",
    8: "Q8_0",
    12: "Q4_K",
    14: "Q6_K",
    30: "BF16",
    143: "PTQ1_0",
}
SUPPORTED = {0, 1, 8, 30}

#: 值要内联进 IR 文档才交给 Rust 求值；超过这个元素数就不算（不降级回 Python 自己算）。
MAX_INLINE_ELEMENTS = int(os.environ.get("ATLAS_BACKEND_MAX_INLINE_ELEMENTS", "2000000"))


class UnsupportedQuantType(Exception):
    def __init__(self, kind: int, tensor: str):
        self.kind = int(kind)
        self.tensor = tensor
        name = KIND_NAMES.get(self.kind, "unknown")
        super().__init__(
            "unsupported_quant_type=%d (%s) for tensor `%s`; no decoder is implemented"
            % (self.kind, name, tensor)
        )


class BackendProblem(ValueError):
    """请求给不出可读的模型 / 张量；不补默认值。"""


# --------------------------------------------------------------------------- 依赖（惰性导入）
def _numpy():
    import numpy as np

    return np


def _gguf_index(uri: str):
    from atlas_runtime.weights import read_gguf_index

    return read_gguf_index(uri)


def _gguf_decode(uri: str, data_start: int, kind: int, dims, offset: int):
    """容器表的**唯一**量化解码器：块布局只在 atlas_runtime/data/gguf_container.json。"""
    from atlas_runtime.gguf_quant import decode_tensor

    return decode_tensor(uri, data_start, {"ggml_type": int(kind),
                                           "dims": [int(v) for v in dims],
                                           "offset": int(offset)})


def _ir_eval():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if root not in sys.path:
        sys.path.insert(0, root)
    from atlas_runtime import ir_eval

    return ir_eval


def _declared_meta(meta: Dict[str, Any]) -> Dict[str, Any]:
    """容器自己声明的模型事实（架构 / 名字 / 层数）；没有的键就留缺，不编。"""
    architecture = meta.get(GGUF_ARCHITECTURE_KEY)
    name = None
    for key in GGUF_NAME_KEYS:
        if meta.get(key) is not None:
            name = meta.get(key)
            break
    count_key = "%s.%s" % (architecture or "", GGUF_LAYER_COUNT_SUFFIX)
    return {"architecture": architecture, "name": name, "layer_count": meta.get(count_key)}


# --------------------------------------------------------------------------- 读取与解码（L1）
def _numel(dims) -> int:
    total = 1
    for dim in dims:
        total *= int(dim)
    return total


def _read_bytes(uri: str, data_start: int, offset: int, nbytes: int) -> bytes:
    with open(uri, "rb") as handle:
        handle.seek(int(data_start) + int(offset))
        data = handle.read(int(nbytes))
    if len(data) != nbytes:
        raise ValueError("tensor 数据截断：期望 %d 字节，实际 %d" % (nbytes, len(data)))
    return data


def _dequantize(uri: str, data_start: int, tensors, name: str):
    """按容器声明的 kind 解码一个张量 ⇒ float64 数组（**搬运/解码，不是派生算术**）。"""
    np = _numpy()
    kind, dims, offset = tensors[name]
    kind = int(kind)
    dims = [int(v) for v in dims]
    if kind not in SUPPORTED:
        raise UnsupportedQuantType(kind, name)
    n = _numel(dims)
    if kind == 0:
        data = _read_bytes(uri, data_start, offset, n * 4)
        return np.frombuffer(data, dtype="<f4").astype(np.float64).reshape(dims)
    if kind == 1:
        data = _read_bytes(uri, data_start, offset, n * 2)
        return np.frombuffer(data, dtype="<f2").astype(np.float64).reshape(dims)
    if kind == 30:
        data = _read_bytes(uri, data_start, offset, n * 2)
        bits = np.frombuffer(data, dtype="<u2").astype(np.uint32) << 16
        return bits.view(np.float32).astype(np.float64).reshape(dims)
    # Q8_0：块布局与缩放因子位置只有一处 —— 容器表的 segments + canonical 解码器。
    values = _gguf_decode(uri, data_start, kind, dims, offset)
    return np.reshape(values, -1, order="F").astype(np.float64).reshape(dims)


def _declared_tensors(tensors, names: List[str]):
    """请求点名的张量在不在容器里；不在就是错误（不跳过、不补空）。"""
    out = []
    for name in names:
        if name not in tensors:
            return None, "tensor key 不存在：%s" % name
        kind, dims, _off = tensors[name]
        out.append(
            {
                "name": name,
                "shape": [int(v) for v in dims],
                "numel": _numel(dims),
                "quant_type": int(kind),
                "quant_name": KIND_NAMES.get(int(kind), "unknown"),
            }
        )
    return out, None


def _open_model(request: Dict[str, Any]):
    """请求 ⇒ (uri, container meta, tensors, data_start)。"""
    uri = str((request.get("model") or {}).get("uri") or "")
    if not uri or not Path(uri).exists():
        raise BackendProblem("model.uri 不存在：%r" % (uri,))
    try:
        meta, tensors, data_start = _gguf_index(uri)
    except (OSError, ValueError) as exc:
        raise BackendProblem("读取 GGUF 索引失败：%s" % exc) from exc
    return uri, meta, tensors, data_start


def _inline_guard(total: int, what: str) -> None:
    if total > MAX_INLINE_ELEMENTS:
        raise BackendProblem(
            "%s 需要把 %d 个元素内联进 IR 计算文档，超过上限 %d；缺的组件是"
            "「计算输入按地址物化」（atlas.computation/2 的张量引用还没有求值侧），"
            "本后端不把权重塞进 JSON，也不退回 Python 自己算"
            % (what, total, MAX_INLINE_ELEMENTS))


def _flat(values) -> List[float]:
    np = _numpy()
    return [float(v) for v in np.asarray(values, dtype=np.float64).reshape(-1).tolist()]


# --------------------------------------------------------------------------- 能力实现
def parameter_norm(request: Dict[str, Any]) -> Dict[str, Any]:
    """一个声明出来的参数族的 Frobenius 范数：‖所有元素拼起来‖（公式 `slice_norm`）。"""
    uri, meta, tensors, data_start = _open_model(request)
    names = [str(v) for v in (request.get("params") or {}).get("tensors") or []]
    if not names:
        return {"status": "error", "reason": "params.tensors 不能为空"}
    declared, error = _declared_tensors(tensors, names)
    if error:
        return {"status": "error", "reason": error, "meta": {"model": _declared_meta(meta)}}
    _inline_guard(sum(item["numel"] for item in declared), "这个参数族")
    carried: List[float] = []
    per_tensor: List[Dict[str, Any]] = []
    try:
        for name in names:
            values = _dequantize(uri, data_start, tensors, name)
            flat = _flat(values)
            carried.extend(flat)
            per_tensor.append({"name": name, "shape": [int(v) for v in values.shape],
                               "numel": len(flat)})
    except UnsupportedQuantType as exc:
        return {"status": "error", "reason": str(exc),
                "meta": {"unsupported_quant_type": exc.kind, "tensor": exc.tensor,
                         "model": _declared_meta(meta), "declared_tensors": declared}}
    except (OSError, ValueError) as exc:
        return {"status": "error", "reason": "读取 tensor 失败：%s" % exc}
    unit = str(request.get("unit") or "scalar")
    try:
        value = float(_ir_eval().evaluate("slice_norm", [("x", carried, unit)], out_unit=unit))
    except Exception as exc:
        return {"status": "error", "reason": "%s: %s" % (type(exc).__name__, exc)}
    if not math.isfinite(value):
        return {"status": "error", "reason": "参数族范数非有限"}
    return {"status": "ok", "value": value, "unit": unit,
            "meta": {"operation": "parameter.norm",
                     "formula": "slice_norm(拼接的全部元素) == sqrt(sum_i ||tensor_i||_F^2)",
                     "evaluator": "atlas compute run via atlas_runtime.ir_eval",
                     "level": "l2_from_rust_formulas",
                     "reader": "atlas_runtime.weights",
                     "model": _declared_meta(meta),
                     "declared_tensors": declared,
                     "per_tensor": per_tensor}}


def vector_cos(request: Dict[str, Any]) -> Dict[str, Any]:
    """同一 frame 里两行（或两帧相同的一组行）的余弦：公式 `slice_cos`。"""
    uri, meta, tensors, data_start = _open_model(request)
    params = request.get("params") or {}
    tensor = str(params.get("tensor") or "")
    rows = [int(v) for v in (params.get("rows") or [])]
    frame = str(params.get("frame") or "")
    model_id = str((request.get("model") or {}).get("id") or "")
    if not tensor or len(rows) != 2:
        return {"status": "error", "reason": "cos 需要 tensor 和恰好两个 rows"}
    declared, error = _declared_tensors(tensors, [tensor])
    if error:
        return {"status": "error", "reason": error, "meta": {"model": _declared_meta(meta)}}
    if not frame:
        frame = "%s/%s/rows" % (model_id, tensor)
    other = params.get("other_tensor")
    other_rows = [int(v) for v in (params.get("other_rows") or [])]
    other_frame = str(params.get("other_frame") or "")
    if other:
        if len(other_rows) != 2:
            return {"status": "error",
                    "reason": "other_tensor 存在时必须给 other_rows 两个索引"}
        if not other_frame:
            other_frame = "%s/%s/rows" % (model_id, other)
        if other_frame != frame:
            # 没有隐式 transport：两个不同 frame 的向量不能相减 / 算余弦。
            return {"status": "error",
                    "reason": "frame mismatch：`%s` != `%s`；没有隐式 transport，"
                              "不能把两个不同 frame 的向量相减/算余弦" % (frame, other_frame),
                    "meta": {"frame": frame, "other_frame": other_frame}}
    try:
        left = _rows(uri, data_start, tensors, tensor, rows)
        right = _rows(uri, data_start, tensors, other, other_rows) if other else left[1:2]
    except UnsupportedQuantType as exc:
        return {"status": "error", "reason": str(exc),
                "meta": {"operation": "vector.cos", "frame": frame,
                         "unsupported_quant_type": exc.kind, "tensor": exc.tensor,
                         "declared_tensors": declared}}
    except (OSError, ValueError) as exc:
        return {"status": "error", "reason": "读取 tensor 失败：%s" % exc}
    unit = str(request.get("unit") or "cosine")
    try:
        value = float(_ir_eval().evaluate(
            "slice_cos", [("x", left[0], "scalar"), ("y", right[0], "scalar")], out_unit=unit))
    except Exception as exc:
        return {"status": "error", "reason": "%s: %s" % (type(exc).__name__, exc)}
    if not math.isfinite(value):
        return {"status": "error", "reason": "向量长度为 0 ⇒ 余弦无定义",
                "meta": {"frame": frame}}
    return {"status": "ok", "value": value, "unit": unit,
            "meta": {"operation": "vector.cos", "formula": "slice_cos",
                     "evaluator": "atlas compute run via atlas_runtime.ir_eval",
                     "level": "l2_from_rust_formulas",
                     "frame": frame, "tensor": tensor, "rows": rows,
                     "reader": "atlas_runtime.weights",
                     "model": _declared_meta(meta), "declared_tensors": declared}}


def _rows(uri: str, data_start: int, tensors, name: str, rows: List[int]) -> List[List[float]]:
    """按请求给的行号取**原始行**（索引不是算术；越界如实报错）。"""
    if not name:
        raise ValueError("缺 tensor 名")
    values = _dequantize(uri, data_start, tensors, name)
    flat = values.reshape(values.shape[0], -1)
    for row in rows:
        if row < 0 or row >= flat.shape[0]:
            raise ValueError("row 越界：%r，shape=%r" % (rows, [int(v) for v in values.shape]))
    return [_flat(flat[int(row)]) for row in rows]


#: 量名 ⇒ 实现；由实现自己声明（入口没有量名表，PY-4）。
#: 与 manifest（``backends/gguf-parameter.json``）的 capabilities 一一对应。
CAPABILITIES = (
    ("parameter.norm", parameter_norm),
    ("vector.cos", vector_cos),
)


def declare(handlers) -> None:
    """把本后端实现的量登记进 worker 的能力注册表。"""
    for quantity, implementation in CAPABILITIES:
        handlers.register(quantity, implementation, source="gguf-parameter")
