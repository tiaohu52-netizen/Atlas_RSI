# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=semantic。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (209, "semantic_run", "atlas.semantic_run/1"),
    (210, "semantic_evaluation", "atlas.semantic_evaluation/1"),
    (211, "semantic_evaluation_inputs", "atlas.semantic_evaluation_inputs/1"),
    (212, "semantic_projection_set", "atlas.semantic_projection_set/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (668, ("semantic_evaluation", 1), "atlas.semantic_evaluation/1"),
    (669, ("semantic_evaluation_inputs", 1), "atlas.semantic_evaluation_inputs/1"),
    (671, ("semantic_projection_set", 1), "atlas.semantic_projection_set/1"),
    (672, ("semantic_run", 1), "atlas.semantic_run/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (668, ("semantic_evaluation", 1), "current"),
    (669, ("semantic_evaluation_inputs", 1), "current"),
    (671, ("semantic_projection_set", 1), "current"),
    (672, ("semantic_run", 1), "current"),
)
