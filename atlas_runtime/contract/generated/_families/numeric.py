# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=numeric。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (262, "numeric_scheme", "atlas.numeric_scheme/1"),
    (263, "reduction_topology", "atlas.reduction_topology/1"),
    (264, "repro_certificate", "atlas.repro_certificate/1"),
    (265, "numeric_bound_request", "atlas.numeric_bound_request/1"),
    (266, "numeric_bound", "atlas.numeric_bound/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (461, ("numeric_bound", 1), "atlas.numeric_bound/1"),
    (462, ("numeric_bound_request", 1), "atlas.numeric_bound_request/1"),
    (463, ("numeric_scheme", 1), "atlas.numeric_scheme/1"),
    (584, ("reduction_topology", 1), "atlas.reduction_topology/1"),
    (595, ("repro_certificate", 1), "atlas.repro_certificate/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (461, ("numeric_bound", 1), "current"),
    (462, ("numeric_bound_request", 1), "current"),
    (463, ("numeric_scheme", 1), "current"),
    (584, ("reduction_topology", 1), "current"),
    (595, ("repro_certificate", 1), "current"),
)
