"""Generic GGUF CPU adapter.

The adapter reads the GGUF container index and supported tensor payloads, then
exposes a small executable parameter surface through the normal ModelAdapter
/ Loaded path. It does not infer a family from a filename.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

# 重依赖在真正用到它们的函数里导入（S4：导入期不碰 torch / numpy）。
# GGUF 的容器索引读取本身是纯 stdlib，缺框架时这个适配器仍应可被发现与解析。

from .. import data_tables, weights
from ..weights_families import declare_weights
from .base import Loaded, ModelAdapter


def _tensor_type(ggml_type: int) -> Dict[str, Any]:
    """GGML 类型号 ⇒ 容器表里的编码事实（类型号只在数据里，不在代码里）。"""
    for item in data_tables.entries("gguf_container", "tensor_types"):
        if int(item["ggml_type"]) == int(ggml_type):
            return item
    raise ValueError("unsupported GGUF quantization type %d；容器表 tensor_types 未登记它"
                     % int(ggml_type))


def _dtype(spec: Dict[str, Any], key: str):
    import numpy as np
    return np.dtype("<" + str(spec[key]))


def _numel(dims):
    out = 1
    for dim in dims:
        out *= int(dim)
    return out


def _read_payload(path, start, offset, nbytes):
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
    with open(path, "rb") as fh:
        fh.seek(begin)
        data = fh.read(nbytes)
    if len(data) != nbytes:
        raise ValueError("GGUF tensor payload truncated: expected %d bytes, got %d" % (nbytes, len(data)))
    return data


def _decode(path, start, tensors, name):
    import numpy as np
    kind, dims, offset = tensors[name]
    spec = _tensor_type(int(kind))
    dims = [int(x) for x in dims]
    n = _numel(dims)
    # 算法由容器表声明的**编码事实**选择（有没有 element_struct / nibble_bytes /
    # quant_struct / bf16_shift），不由类型名字符串分派。
    if spec.get("bf16_shift"):
        raw = np.frombuffer(_read_payload(path, start, offset, n * 2), dtype="<u2")
        return (raw.astype(np.uint32) << 16).view(np.float32).reshape(dims)
    if "element_struct" in spec:
        dtype = _dtype(spec, "element_struct")
        raw = _read_payload(path, start, offset, n * dtype.itemsize)
        return np.frombuffer(raw, dtype=dtype).astype(np.float32).reshape(dims)
    block = int(spec["block_elements"])
    if n % block:
        raise ValueError("GGUF type %s tensor %s has %d elements, not a multiple of %d"
                         % (spec.get("id"), name, n, block))
    scale = _dtype(spec, "scale_struct")
    if "nibble_bytes" in spec:
        nibble_bytes = int(spec["nibble_bytes"])
        block_bytes = nibble_bytes + scale.itemsize
        raw = _read_payload(path, start, offset, (n // block) * block_bytes)
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, block_bytes)
        scales = np.frombuffer(blocks[:, nibble_bytes:].copy().tobytes(),
                               dtype=scale).astype(np.float32)
        packed = blocks[:, :nibble_bytes]
        low = (packed & 0x0F).astype(np.int16) - 8
        high = (packed >> 4).astype(np.int16) - 8
        values = np.stack((low, high), axis=-1).reshape(-1).astype(np.float32)
        return (scales[:, None] * values.reshape(-1, block)).reshape(dims)
    if "quant_struct" in spec:
        quant = _dtype(spec, "quant_struct")
        block_bytes = block * quant.itemsize + scale.itemsize
        raw = _read_payload(path, start, offset, (n // block) * block_bytes)
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, block_bytes)
        if spec.get("scale_first"):
            scales = np.frombuffer(blocks[:, :scale.itemsize].copy().tobytes(),
                                   dtype=scale).astype(np.float32)
            codes = blocks[:, scale.itemsize:]
        else:
            scales = np.frombuffer(blocks[:, -scale.itemsize:].copy().tobytes(),
                                   dtype=scale).astype(np.float32)
            codes = blocks[:, :-scale.itemsize]
        quantized = np.frombuffer(codes.copy().tobytes(), dtype=quant).astype(np.float32)
        return (scales[:, None] * quantized.reshape(-1, block)).reshape(dims)
    raise ValueError("GGUF type %r 的编码事实不完整：既没有 element_struct，"
                     "也没有 nibble_bytes / quant_struct" % spec.get("id"))


def _gguf_parameter_model(uri: str, metadata: Dict[str, Any], tensors, data_start: int):
    """按需定义并创建 GGUF 参数面：模块导入期不需要 torch（S4 / PY-10）。

    这个类没有外部消费者，工厂是唯一创建点，所以把类定义移到这里不会缩窄
    任何公共接口；``type(model).__name__`` 与 manifest/provenance 原样保留。
    """
    import torch
    import torch.nn as nn

    class GGUFParameterModel(nn.Module):
        """Read-only GGUF tensor surface; it is not a language-model forward."""

        def __init__(self, uri: str, metadata: Dict[str, Any], tensors, data_start: int):
            super().__init__()
            self.uri = uri
            self.metadata = dict(metadata)
            self.tensor_names = tuple(sorted(tensors))
            self._tensor_specs = dict(tensors)
            self._data_start = int(data_start)

        def tensor(self, name: str) -> torch.Tensor:
            import torch
            if not isinstance(name, str):
                raise TypeError("GGUF tensor name must be a string")
            if name not in self._tensor_specs:
                raise KeyError("GGUF tensor not declared: %s" % name)
            return torch.from_numpy(
                _decode(self.uri, self._data_start, self._tensor_specs, name).copy())

        def forward(self, input_ids=None, *, tensors=None):
            """Read selected parameter tensors; never accepts or returns model logits."""
            if input_ids is not None:
                raise NotImplementedError("GGUF parameter surface has no model forward/logits execution")
            if tensors is None:
                names = list(self.tensor_names)
            elif isinstance(tensors, (str, bytes)):
                raise TypeError("tensors must be an iterable of declared names")
            else:
                names = list(tensors)
            if not names:
                raise ValueError("at least one GGUF tensor is required")
            if any(not isinstance(name, str) for name in names):
                raise TypeError("GGUF tensor names must be strings")
            if len(set(names)) != len(names):
                raise ValueError("GGUF tensor selection contains duplicates")
            values = [self.tensor(name) for name in names]
            from ..ir_eval import evaluate

            flattened = [value.reshape(-1).tolist() for value in values]
            norm = evaluate("slice_norm",
                            [("x", [item for row in flattened for item in row], "scalar")])
            return {"parameter_norm": norm, "tensors": names,
                    "architecture": self.metadata.get("general.architecture")}

    return GGUFParameterModel(uri, metadata, tensors, data_start).eval()


class GGUFAdapter(ModelAdapter):
    name = "gguf"
    kinds = ("gguf:",)
    summary = "通用 GGUF 容器（CPU 索引、可读 tensor surface）"

    def claims_artifact(self, location: str) -> bool:
        if not os.path.isfile(location):
            return False
        try:
            return weights.container_kind(location) == "gguf"
        except (OSError, ValueError):
            return False

    def load(self, spec: str, device: str = "cpu", **kw) -> Loaded:
        if str(device) != "cpu":
            raise ValueError("通用 GGUF 适配器当前只支持 CPU；量化读取必须显式保持在 CPU")
        resolution = self.claims(spec)
        if resolution is None:
            raise ValueError("GGUF adapter does not claim %r" % spec)
        uri = self.location_of(spec)
        metadata, tensors, data_start = weights.read_gguf_index(uri)
        # Decode during load so an unsupported quantization fails before a model
        # is advertised as executable.
        for name in sorted(tensors):
            _decode(uri, data_start, tensors, name)
        structure = declare_weights(uri)
        model = _gguf_parameter_model(uri, metadata, tensors, data_start)
        manifest = dict(structure)
        manifest.update({
            "capabilities": {"execution": False, "readout": False, "parameter_surface": True},
            "execution": {"status": "not_ready", "device": "cpu", "tensor_count": len(tensors),
                           "surface": ["tensor", "parameter_norm", "forward"],
                           "reason": "GGUF adapter exposes parameters only; no logits execution"},
            "artifact": {"uri": uri, "architecture": metadata.get("general.architecture"),
                          "data_start": int(data_start)},
        })
        return Loaded(model=model, manifest=manifest,
                      meta={"name": metadata.get("general.name") or os.path.basename(uri),
                            "spec": spec, "device": "cpu", "adapter": self.name,
                            "uri": uri, "architecture": metadata.get("general.architecture")},
                      roles=structure.get("roles") or {}, row_source=None)
