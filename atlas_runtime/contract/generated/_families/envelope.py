# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=envelope。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (213, "answerable_request", "atlas.answerable_request/1"),
    (214, "evidence_assessment", "atlas.evidence_assessment/1"),
    (215, "revalidation_request", "atlas.revalidation_request/1"),
    (216, "update_assessment", "atlas.update_assessment/1"),
    (217, "witness_request", "atlas.witness_request/1"),
    (218, "executable_witness", "atlas.executable_witness/1"),
    (219, "sensitivity_request", "atlas.sensitivity_request/1"),
    (220, "method_sensitivity", "atlas.method_sensitivity/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (28, ("answerable_request", 1), "atlas.answerable_request/1"),
    (208, ("evidence_assessment", 1), "atlas.evidence_assessment/1"),
    (211, ("executable_witness", 1), "atlas.executable_witness/1"),
    (401, ("method_sensitivity", 1), "atlas.method_sensitivity/1"),
    (607, ("revalidation_request", 1), "atlas.revalidation_request/1"),
    (673, ("sensitivity_request", 1), "atlas.sensitivity_request/1"),
    (836, ("update_assessment", 1), "atlas.update_assessment/1"),
    (880, ("witness_request", 1), "atlas.witness_request/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (28, ("answerable_request", 1), "current"),
    (208, ("evidence_assessment", 1), "current"),
    (211, ("executable_witness", 1), "current"),
    (401, ("method_sensitivity", 1), "current"),
    (607, ("revalidation_request", 1), "current"),
    (673, ("sensitivity_request", 1), "current"),
    (836, ("update_assessment", 1), "current"),
    (880, ("witness_request", 1), "current"),
)
