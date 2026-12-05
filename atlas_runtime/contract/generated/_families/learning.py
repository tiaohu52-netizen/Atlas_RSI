# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=learning。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (272, "generalization_bound_request", "atlas.generalization_bound_request/1"),
    (273, "generalization_bound", "atlas.generalization_bound/1"),
    (274, "computability_grade_request", "atlas.computability_grade_request/1"),
    (275, "computability_grade", "atlas.computability_grade/1"),
    (276, "bound_gap_request", "atlas.bound_gap_request/1"),
    (277, "bound_gap", "atlas.bound_gap/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (66, ("bound_gap", 1), "atlas.bound_gap/1"),
    (67, ("bound_gap_request", 1), "atlas.bound_gap_request/1"),
    (135, ("computability_grade", 1), "atlas.computability_grade/1"),
    (136, ("computability_grade_request", 1), "atlas.computability_grade_request/1"),
    (277, ("generalization_bound", 1), "atlas.generalization_bound/1"),
    (278, ("generalization_bound_request", 1), "atlas.generalization_bound_request/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (66, ("bound_gap", 1), "current"),
    (67, ("bound_gap_request", 1), "current"),
    (135, ("computability_grade", 1), "current"),
    (136, ("computability_grade_request", 1), "current"),
    (277, ("generalization_bound", 1), "current"),
    (278, ("generalization_bound_request", 1), "current"),
)
