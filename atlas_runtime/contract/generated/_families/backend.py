# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=backend。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (78, "backend", "atlas.backend/1"),
    (79, "backend_request", "atlas.backend_request/1"),
    (80, "backend_result", "atlas.backend_result/1"),
    (81, "backend_selection", "atlas.backend_selection/1"),
    (82, "backend_manifest_set", "atlas.backend_manifest_set/1"),
    (83, "backend_result_validation", "atlas.backend_result_validation/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (47, ("backend", 1), "atlas.backend/1"),
    (48, ("backend_manifest_set", 1), "atlas.backend_manifest_set/1"),
    (49, ("backend_request", 1), "atlas.backend_request/1"),
    (51, ("backend_result", 1), "atlas.backend_result/1"),
    (52, ("backend_result_validation", 1), "atlas.backend_result_validation/1"),
    (53, ("backend_selection", 1), "atlas.backend_selection/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (47, ("backend", 1), "current"),
    (48, ("backend_manifest_set", 1), "current"),
    (49, ("backend_request", 1), "current"),
    (51, ("backend_result", 1), "current"),
    (52, ("backend_result_validation", 1), "current"),
    (53, ("backend_selection", 1), "current"),
)
