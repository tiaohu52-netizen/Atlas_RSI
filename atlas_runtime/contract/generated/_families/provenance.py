# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=provenance。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (597, "identity", "atlas.identity/1"),
    (598, "provenance_request", "atlas.provenance_request/1"),
    (599, "provenance_resolution", "atlas.provenance_resolution/1"),
    (600, "identity_compare_request", "atlas.identity_compare_request/1"),
    (601, "identity_comparison", "atlas.identity_comparison/1"),
    (602, "provenance_witness_request", "atlas.provenance_witness_request/1"),
    (603, "provenance_witness", "atlas.provenance_witness/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (301, ("identity", 1), "atlas.identity/1"),
    (302, ("identity_compare_request", 1), "atlas.identity_compare_request/1"),
    (303, ("identity_comparison", 1), "atlas.identity_comparison/1"),
    (551, ("provenance_request", 1), "atlas.provenance_request/1"),
    (552, ("provenance_resolution", 1), "atlas.provenance_resolution/1"),
    (553, ("provenance_witness", 1), "atlas.provenance_witness/1"),
    (554, ("provenance_witness_request", 1), "atlas.provenance_witness_request/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (301, ("identity", 1), "current"),
    (302, ("identity_compare_request", 1), "current"),
    (303, ("identity_comparison", 1), "current"),
    (551, ("provenance_request", 1), "current"),
    (552, ("provenance_resolution", 1), "current"),
    (553, ("provenance_witness", 1), "current"),
    (554, ("provenance_witness_request", 1), "current"),
)
