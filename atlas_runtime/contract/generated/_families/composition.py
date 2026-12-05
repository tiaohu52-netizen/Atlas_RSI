# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=composition。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (834, "composition_reading", "atlas.composition_reading/1"),
    (835, "composition_request", "atlas.composition_request/1"),
    (836, "composition_topology", "atlas.composition_topology/1"),
    (837, "composition_arms", "atlas.composition_arms/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (130, ("composition_arms", 1), "atlas.composition_arms/1"),
    (131, ("composition_reading", 1), "atlas.composition_reading/1"),
    (132, ("composition_request", 1), "atlas.composition_request/1"),
    (134, ("composition_topology", 1), "atlas.composition_topology/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (130, ("composition_arms", 1), "current"),
    (131, ("composition_reading", 1), "current"),
    (132, ("composition_request", 1), "current"),
    (134, ("composition_topology", 1), "current"),
)
