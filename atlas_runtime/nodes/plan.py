from __future__ import annotations
from atlas_runtime.py_discipline import default

import json
from typing import Any, Dict

from .contracts import CapturePolicy, NodeSpec, ObservationMode, Phase
from .resolver import NodeResolver


def load_plan(path: str):
    """读节点计划 JSON，得到 :class:`NodeSpec` 列表。

    可选字段 ``selector``（层号 / 名字正则）直接读入 ``NodeSpec.selector``；
    计划里写了 ``transform`` 的名字也不在这里解析——transform 函数必须由调用方
    显式提供，未提供时 ``attach`` 会 fail-closed 报错。
    """
    with open(path, encoding="utf-8") as stream:
        doc = json.load(stream)
    specs = []
    for row in doc.get("nodes", []):
        metadata = row.get("metadata") or {}
        selector = row.get("selector")
        if selector is None:
            selector = metadata.get("selector")
        specs.append(NodeSpec(
            id=row["id"], target=row["target"],
            target_kind=row.get("target_kind", "module"),
            port=row.get("port", "output"),
            mode=ObservationMode(row.get("mode", "observe")),
            phase=Phase(row.get("phase", "forward")),
            capture=CapturePolicy(row.get("capture", "stats_only")),
            every=int(row.get("every", default("every"))), window=int(row.get("window", default("window"))),
            roles=tuple(row.get("roles", ())), transform=None,
            metadata=metadata, selector=selector,
        ))
    return specs


def describe(model, manifest: Dict[str, Any], specs):
    """只读描述：每个节点计划落到哪些模块（不挂任何钩子）。"""
    resolver = NodeResolver(model, manifest)
    return [resolver.describe(spec) for spec in specs]
