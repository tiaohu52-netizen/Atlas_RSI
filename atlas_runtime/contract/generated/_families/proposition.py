# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=proposition。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (811, "proposition", "atlas.proposition/1"),
    (812, "counterexample", "atlas.counterexample/1"),
    (813, "law", "atlas.law/1"),
    (814, "law_reference", "atlas.law_reference/1"),
    (815, "transfer", "atlas.transfer/1"),
    (816, "reference_acceptance", "atlas.reference_acceptance/1"),
    (817, "law_revision", "atlas.law_revision/1"),
    (818, "law_quality_order", "atlas.law_quality_order/1"),
    (819, "reference_evidence", "atlas.reference_evidence/1"),
    (820, "domain_restriction", "atlas.domain_restriction/1"),
    (821, "law_ratification", "atlas.law_ratification/1"),
    (822, "law_ledger", "atlas.law_ledger/1"),
    (823, "proposition_define_request", "atlas.proposition_define_request/1"),
    (824, "proposition_attack_request", "atlas.proposition_attack_request/1"),
    (825, "proposition_transfer_request", "atlas.proposition_transfer_request/1"),
    (826, "proposition_crystallize_request", "atlas.proposition_crystallize_request/1"),
    (827, "proposition_reference_request", "atlas.proposition_reference_request/1"),
    (828, "accept_reference_request", "atlas.accept_reference_request/1"),
    (829, "propose_revision_request", "atlas.propose_revision_request/1"),
    (830, "order_laws_request", "atlas.order_laws_request/1"),
    (831, "reference_evidence_request", "atlas.reference_evidence_request/1"),
    (832, "proposition_restrict_domain_request", "atlas.proposition_restrict_domain_request/1"),
    (833, "proposition_ratify_request", "atlas.proposition_ratify_request/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (0, ("accept_reference_request", 1), "atlas.accept_reference_request/1"),
    (163, ("counterexample", 1), "atlas.counterexample/1"),
    (194, ("domain_restriction", 1), "atlas.domain_restriction/1"),
    (342, ("law", 1), "atlas.law/1"),
    (343, ("law_ledger", 1), "atlas.law_ledger/1"),
    (344, ("law_quality_order", 1), "atlas.law_quality_order/1"),
    (345, ("law_ratification", 1), "atlas.law_ratification/1"),
    (346, ("law_reference", 1), "atlas.law_reference/1"),
    (347, ("law_revision", 1), "atlas.law_revision/1"),
    (485, ("order_laws_request", 1), "atlas.order_laws_request/1"),
    (541, ("propose_revision_request", 1), "atlas.propose_revision_request/1"),
    (542, ("proposition", 1), "atlas.proposition/1"),
    (543, ("proposition_attack_request", 1), "atlas.proposition_attack_request/1"),
    (544, ("proposition_crystallize_request", 1), "atlas.proposition_crystallize_request/1"),
    (545, ("proposition_define_request", 1), "atlas.proposition_define_request/1"),
    (546, ("proposition_ratify_request", 1), "atlas.proposition_ratify_request/1"),
    (547, ("proposition_reference_request", 1), "atlas.proposition_reference_request/1"),
    (548, ("proposition_restrict_domain_request", 1), "atlas.proposition_restrict_domain_request/1"),
    (549, ("proposition_transfer_request", 1), "atlas.proposition_transfer_request/1"),
    (585, ("reference_acceptance", 1), "atlas.reference_acceptance/1"),
    (586, ("reference_evidence", 1), "atlas.reference_evidence/1"),
    (587, ("reference_evidence_request", 1), "atlas.reference_evidence_request/1"),
    (812, ("transfer", 1), "atlas.transfer/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (0, ("accept_reference_request", 1), "current"),
    (163, ("counterexample", 1), "current"),
    (194, ("domain_restriction", 1), "current"),
    (342, ("law", 1), "current"),
    (343, ("law_ledger", 1), "current"),
    (344, ("law_quality_order", 1), "current"),
    (345, ("law_ratification", 1), "current"),
    (346, ("law_reference", 1), "current"),
    (347, ("law_revision", 1), "current"),
    (485, ("order_laws_request", 1), "current"),
    (541, ("propose_revision_request", 1), "current"),
    (542, ("proposition", 1), "current"),
    (543, ("proposition_attack_request", 1), "current"),
    (544, ("proposition_crystallize_request", 1), "current"),
    (545, ("proposition_define_request", 1), "current"),
    (546, ("proposition_ratify_request", 1), "current"),
    (547, ("proposition_reference_request", 1), "current"),
    (548, ("proposition_restrict_domain_request", 1), "current"),
    (549, ("proposition_transfer_request", 1), "current"),
    (585, ("reference_acceptance", 1), "current"),
    (586, ("reference_evidence", 1), "current"),
    (587, ("reference_evidence_request", 1), "current"),
    (812, ("transfer", 1), "current"),
)
