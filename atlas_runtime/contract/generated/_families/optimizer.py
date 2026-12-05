# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=optimizer。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (278, "curvature_spectrum", "atlas.curvature_spectrum/1"),
    (279, "update_stability", "atlas.update_stability/1"),
    (280, "convergence_rate", "atlas.convergence_rate/1"),
    (281, "adam_precondition", "atlas.adam_precondition/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (14, ("adam_precondition", 1), "atlas.adam_precondition/1"),
    (148, ("convergence_rate", 1), "atlas.convergence_rate/1"),
    (175, ("curvature_spectrum", 1), "atlas.curvature_spectrum/1"),
    (837, ("update_stability", 1), "atlas.update_stability/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (14, ("adam_precondition", 1), "current"),
    (148, ("convergence_rate", 1), "current"),
    (175, ("curvature_spectrum", 1), "current"),
    (837, ("update_stability", 1), "current"),
)
