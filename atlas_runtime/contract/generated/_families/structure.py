# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=structure。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (193, "model_graph", "atlas.model_graph/1"),
    (194, "pattern_set", "atlas.pattern_set/1"),
    (195, "role_annotation", "atlas.role_annotation/1"),
    (196, "equation", "atlas.equation/1"),
    (197, "canonical_request", "atlas.canonical_request/1"),
    (198, "canonical_result", "atlas.canonical_result/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (82, ("canonical_request", 1), "atlas.canonical_request/1"),
    (83, ("canonical_result", 1), "atlas.canonical_result/1"),
    (203, ("equation", 1), "atlas.equation/1"),
    (422, ("model_graph", 1), "atlas.model_graph/1"),
    (499, ("pattern_set", 1), "atlas.pattern_set/1"),
    (620, ("role_annotation", 1), "atlas.role_annotation/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (82, ("canonical_request", 1), "current"),
    (83, ("canonical_result", 1), "current"),
    (203, ("equation", 1), "current"),
    (422, ("model_graph", 1), "current"),
    (499, ("pattern_set", 1), "current"),
    (620, ("role_annotation", 1), "current"),
)
