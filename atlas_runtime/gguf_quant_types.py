"""GGUF 容器表里的类型事实：类型登记表与结构化异常。"""

from __future__ import annotations
from typing import Any, Dict, List, Mapping, Optional, Sequence
from atlas_runtime import data_tables

#: 容器格式事实的唯一存放处
CONTAINER_TABLE = "gguf_container"

class UnsupportedQuantFormat(ValueError):
    """结构化异常：说清缺哪条格式事实。

    missing 列出缺失的事实键；ggml_type 指出是哪个类型号。
    """

    def __init__(self, message: str, *, ggml_type: Optional[int] = None,
                 missing: Optional[Sequence[str]] = None) -> None:
        super().__init__(message)
        self.ggml_type = None if ggml_type is None else int(ggml_type)
        self.missing = [str(item) for item in (missing or [])]

def registered_types() -> List[Dict[str, Any]]:
    """数据表里登记的全部张量类型（副本，调用方改了不影响表）。"""
    return [dict(item) for item in data_tables.entries(CONTAINER_TABLE, "tensor_types")]

def lookup(ggml_type: int) -> Dict[str, Any]:
    """按类型号取该类型的格式事实；未登记 => 结构化异常。"""
    for item in registered_types():
        if int(item["ggml_type"]) == int(ggml_type):
            return item
    raise UnsupportedQuantFormat(
        "容器表 tensor_types 未登记 ggml 类型号 %d" % int(ggml_type),
        ggml_type=int(ggml_type),
        missing=["tensor_types.ggml_type=%d" % int(ggml_type)])
