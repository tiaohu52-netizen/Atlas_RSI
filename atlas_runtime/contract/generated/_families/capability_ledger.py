# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=capability-ledger。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (551, "capability_ledger_entry", "atlas.capability_ledger_entry/1"),
    (552, "capability_ledger_slot", "atlas.capability_ledger_slot/1"),
    (553, "capability_ledger_evidence", "atlas.capability_ledger_evidence/1"),
    (554, "capability_ledger_delta", "atlas.capability_ledger_delta/1"),
    (555, "capability_ledger_recovery", "atlas.capability_ledger_recovery/1"),
    (556, "capability_ledger_map", "atlas.capability_ledger_map/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (93, ("capability_ledger_delta", 1), "atlas.capability_ledger_delta/1"),
    (94, ("capability_ledger_entry", 1), "atlas.capability_ledger_entry/1"),
    (95, ("capability_ledger_evidence", 1), "atlas.capability_ledger_evidence/1"),
    (96, ("capability_ledger_map", 1), "atlas.capability_ledger_map/1"),
    (97, ("capability_ledger_recovery", 1), "atlas.capability_ledger_recovery/1"),
    (98, ("capability_ledger_slot", 1), "atlas.capability_ledger_slot/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (93, ("capability_ledger_delta", 1), "current"),
    (94, ("capability_ledger_entry", 1), "current"),
    (95, ("capability_ledger_evidence", 1), "current"),
    (96, ("capability_ledger_map", 1), "current"),
    (97, ("capability_ledger_recovery", 1), "current"),
    (98, ("capability_ledger_slot", 1), "current"),
)
