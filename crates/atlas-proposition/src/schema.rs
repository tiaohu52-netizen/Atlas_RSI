//! 命题组件契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 四份产物契约（命题、反例、规律、规律参照）与五份操作请求全部由本 crate 的真实类型生成。

use schemars::schema_for;
use serde_json::Value;

use crate::{
    AcceptReferenceRequest, AttackRequest, Counterexample, CrystallizeRequest, DefineRequest,
    DomainRestriction, Law, LawQualityOrder, LawLedger, LawRatification, LawReference, LawRevision,
    OrderLawsRequest, Proposition, ProposeRevisionRequest, RatifyRequest, ReferenceAcceptance,
    ReferenceEvidence, ReferenceEvidenceRequest, ReferenceRequest, RestrictDomainRequest,
    Transfer, TransferRequest, SCHEMA_ACCEPT_REFERENCE_REQUEST, SCHEMA_ATTACK_REQUEST,
    SCHEMA_COUNTEREXAMPLE, SCHEMA_CRYSTALLIZE_REQUEST, SCHEMA_DEFINE_REQUEST,
    SCHEMA_DOMAIN_RESTRICTION, SCHEMA_LAW, SCHEMA_LAW_LEDGER, SCHEMA_LAW_QUALITY_ORDER, SCHEMA_LAW_RATIFICATION,
    SCHEMA_LAW_REFERENCE, SCHEMA_LAW_REVISION, SCHEMA_ORDER_LAWS_REQUEST,
    SCHEMA_PROPOSITION, SCHEMA_PROPOSE_REVISION_REQUEST, SCHEMA_RATIFY_REQUEST,
    SCHEMA_REFERENCE_ACCEPTANCE, SCHEMA_REFERENCE_EVIDENCE, SCHEMA_REFERENCE_EVIDENCE_REQUEST,
    SCHEMA_REFERENCE_REQUEST, SCHEMA_RESTRICT_DOMAIN_REQUEST, SCHEMA_TRANSFER,
    SCHEMA_TRANSFER_REQUEST,
};

/// 可导出的命题组件契约 kind（11 产物 + 11 请求）。
pub const SCHEMA_KINDS: [&str; 23] = [
    "proposition",
    "counterexample",
    "law",
    "law_reference",
    "transfer",
    "reference_acceptance",
    "law_revision",
    "law_quality_order",
    "reference_evidence",
    "domain_restriction",
    "law_ratification",
    "law_ledger",
    "proposition_define_request",
    "proposition_attack_request",
    "proposition_transfer_request",
    "proposition_crystallize_request",
    "proposition_reference_request",
    "accept_reference_request",
    "propose_revision_request",
    "order_laws_request",
    "reference_evidence_request",
    "proposition_restrict_domain_request",
    "proposition_ratify_request",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 23] = [
    ("proposition", SCHEMA_PROPOSITION),
    ("counterexample", SCHEMA_COUNTEREXAMPLE),
    ("law", SCHEMA_LAW),
    ("law_reference", SCHEMA_LAW_REFERENCE),
    ("transfer", SCHEMA_TRANSFER),
    ("reference_acceptance", SCHEMA_REFERENCE_ACCEPTANCE),
    ("law_revision", SCHEMA_LAW_REVISION),
    ("law_quality_order", SCHEMA_LAW_QUALITY_ORDER),
    ("reference_evidence", SCHEMA_REFERENCE_EVIDENCE),
    ("domain_restriction", SCHEMA_DOMAIN_RESTRICTION),
    ("law_ratification", SCHEMA_LAW_RATIFICATION),
    ("law_ledger", SCHEMA_LAW_LEDGER),
    ("proposition_define_request", SCHEMA_DEFINE_REQUEST),
    ("proposition_attack_request", SCHEMA_ATTACK_REQUEST),
    ("proposition_transfer_request", SCHEMA_TRANSFER_REQUEST),
    ("proposition_crystallize_request", SCHEMA_CRYSTALLIZE_REQUEST),
    ("proposition_reference_request", SCHEMA_REFERENCE_REQUEST),
    ("accept_reference_request", SCHEMA_ACCEPT_REFERENCE_REQUEST),
    ("propose_revision_request", SCHEMA_PROPOSE_REVISION_REQUEST),
    ("order_laws_request", SCHEMA_ORDER_LAWS_REQUEST),
    ("reference_evidence_request", SCHEMA_REFERENCE_EVIDENCE_REQUEST),
    ("proposition_restrict_domain_request", SCHEMA_RESTRICT_DOMAIN_REQUEST),
    ("proposition_ratify_request", SCHEMA_RATIFY_REQUEST),
];

/// 由 schema id 反查 kind。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    let schema = match kind {
        "proposition" => schema_for!(Proposition),
        "counterexample" => schema_for!(Counterexample),
        "law" => schema_for!(Law),
        "law_reference" => schema_for!(LawReference),
        "transfer" => schema_for!(Transfer),
        "reference_acceptance" => schema_for!(ReferenceAcceptance),
        "law_revision" => schema_for!(LawRevision),
        "law_quality_order" => schema_for!(LawQualityOrder),
        "reference_evidence" => schema_for!(ReferenceEvidence),
        "domain_restriction" => schema_for!(DomainRestriction),
        "law_ratification" => schema_for!(LawRatification),
        "law_ledger" => schema_for!(LawLedger),
        "proposition_define_request" => schema_for!(DefineRequest),
        "proposition_attack_request" => schema_for!(AttackRequest),
        "proposition_transfer_request" => schema_for!(TransferRequest),
        "proposition_crystallize_request" => schema_for!(CrystallizeRequest),
        "proposition_reference_request" => schema_for!(ReferenceRequest),
        "accept_reference_request" => schema_for!(AcceptReferenceRequest),
        "propose_revision_request" => schema_for!(ProposeRevisionRequest),
        "order_laws_request" => schema_for!(OrderLawsRequest),
        "reference_evidence_request" => schema_for!(ReferenceEvidenceRequest),
        "proposition_restrict_domain_request" => schema_for!(RestrictDomainRequest),
        "proposition_ratify_request" => schema_for!(RatifyRequest),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("proposition schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;