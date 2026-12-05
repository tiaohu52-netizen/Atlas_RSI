# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=core。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (0, "bundle", "atlas.bundle/2"),
    (1, "bundle_sidecar", "atlas.bundle_sidecar/1"),
    (2, "snapshot", "atlas.snapshot/2"),
    (3, "scene", "atlas.scene/1"),
    (4, "protocol", "atlas.protocol/1"),
    (5, "rows", "atlas.rows/1"),
    (6, "normalize_request", "atlas.normalize_request/1"),
    (7, "normalized_definition", "atlas.normalized_definition/1"),
    (8, "model_manifest", "atlas.model_manifest/1"),
    (9, "cooperative_edit_report", "atlas.cooperative_edit_report/1"),
    (10, "cooperative_patch", "atlas.cooperative_patch/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (71, ("bundle", 1), "atlas.bundle/1"),
    (72, ("bundle", 2), "atlas.bundle/2"),
    (73, ("bundle_sidecar", 1), "atlas.bundle_sidecar/1"),
    (157, ("cooperative_edit_report", 1), "atlas.cooperative_edit_report/1"),
    (159, ("cooperative_patch", 1), "atlas.cooperative_patch/1"),
    (426, ("model_manifest", 1), "atlas.model_manifest/1"),
    (455, ("normalize_request", 1), "atlas.normalize_request/1"),
    (456, ("normalized_definition", 1), "atlas.normalized_definition/1"),
    (550, ("protocol", 1), "atlas.protocol/1"),
    (632, ("rows", 1), "atlas.rows/1"),
    (654, ("scene", 1), "atlas.scene/1"),
    (686, ("snapshot", 1), "atlas.snapshot/1"),
    (687, ("snapshot", 2), "atlas.snapshot/2"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (71, ("bundle", 1), "alias"),
    (72, ("bundle", 2), "current"),
    (73, ("bundle_sidecar", 1), "current"),
    (157, ("cooperative_edit_report", 1), "current"),
    (159, ("cooperative_patch", 1), "current"),
    (426, ("model_manifest", 1), "current"),
    (455, ("normalize_request", 1), "current"),
    (456, ("normalized_definition", 1), "current"),
    (550, ("protocol", 1), "current"),
    (632, ("rows", 1), "current"),
    (654, ("scene", 1), "current"),
    (686, ("snapshot", 1), "alias"),
    (687, ("snapshot", 2), "current"),
)
