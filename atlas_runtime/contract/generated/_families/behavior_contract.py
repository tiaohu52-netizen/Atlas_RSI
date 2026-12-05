# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=behavior_contract。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (687, "behavior_contract", "atlas.behavior_contract/1"),
    (688, "behavior_projection", "atlas.behavior_projection/1"),
    (689, "behavior_witness_request", "atlas.behavior_witness_request/1"),
    (690, "behavior_witness_report", "atlas.behavior_witness_report/1"),
    (691, "io_witness", "atlas.io_witness/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (60, ("behavior_contract", 1), "atlas.behavior_contract/1"),
    (61, ("behavior_projection", 1), "atlas.behavior_projection/1"),
    (62, ("behavior_witness_report", 1), "atlas.behavior_witness_report/1"),
    (63, ("behavior_witness_request", 1), "atlas.behavior_witness_request/1"),
    (326, ("io_witness", 1), "atlas.io_witness/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (60, ("behavior_contract", 1), "current"),
    (61, ("behavior_projection", 1), "current"),
    (62, ("behavior_witness_report", 1), "current"),
    (63, ("behavior_witness_request", 1), "current"),
    (326, ("io_witness", 1), "current"),
)
