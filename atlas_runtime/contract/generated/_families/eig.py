# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=eig。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (326, "eigen_condition_request", "atlas.eigen_condition_request/1"),
    (327, "eigen_condition", "atlas.eigen_condition/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (201, ("eigen_condition", 1), "atlas.eigen_condition/1"),
    (202, ("eigen_condition_request", 1), "atlas.eigen_condition_request/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (201, ("eigen_condition", 1), "current"),
    (202, ("eigen_condition_request", 1), "current"),
)
