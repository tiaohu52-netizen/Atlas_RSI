# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=ledger。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (58, "self_report", "atlas.self_report/1"),
    (59, "role", "atlas.role/1"),
    (60, "query_candidates", "atlas.query_candidates/1"),
    (61, "query_plan", "atlas.query_plan/1"),
    (62, "program_ledger", "atlas.program_ledger/1"),
    (63, "ledger_audit", "atlas.ledger_audit/1"),
    (64, "role_build_request", "atlas.role_build_request/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (350, ("ledger_audit", 1), "atlas.ledger_audit/1"),
    (533, ("program_ledger", 1), "atlas.program_ledger/1"),
    (566, ("query_candidates", 1), "atlas.query_candidates/1"),
    (568, ("query_plan", 1), "atlas.query_plan/1"),
    (617, ("role", 1), "atlas.role/1"),
    (621, ("role_build_request", 1), "atlas.role_build_request/1"),
    (658, ("self_report", 1), "atlas.self_report/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (350, ("ledger_audit", 1), "current"),
    (533, ("program_ledger", 1), "current"),
    (566, ("query_candidates", 1), "current"),
    (568, ("query_plan", 1), "current"),
    (617, ("role", 1), "current"),
    (621, ("role_build_request", 1), "current"),
    (658, ("self_report", 1), "current"),
)
