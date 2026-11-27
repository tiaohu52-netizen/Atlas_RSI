//! 在目录中登记命题、规律、反例与参照操作。
//!
//! 适用范围检查决定某条规律能否作为参照。修订与排序操作分别提出调整方案和比较多个质量指标。
//! 参照需要对应的批准及测量依据。

use crate::adapters::adapter::{failure, operation, parse, ready, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_proposition::{
    accept_reference, attack_proposition, crystallize_law, define_proposition, law_reference,
    order_laws, propose_revision, ratify_law, restrict_domain, supply_reference_evidence,
    transfer_law, AcceptReferenceRequest, AttackRequest, CrystallizeRequest, DefineRequest,
    OrderLawsRequest, PropositionError, ProposeRevisionRequest, RatifyRequest,
    ReferenceEvidenceRequest, ReferenceRequest, RestrictDomainRequest, TransferRequest,
    SCHEMA_ACCEPT_REFERENCE_REQUEST, SCHEMA_ATTACK_REQUEST, SCHEMA_COUNTEREXAMPLE,
    SCHEMA_CRYSTALLIZE_REQUEST, SCHEMA_DEFINE_REQUEST, SCHEMA_DOMAIN_RESTRICTION, SCHEMA_LAW,
    SCHEMA_LAW_QUALITY_ORDER, SCHEMA_LAW_RATIFICATION, SCHEMA_LAW_REFERENCE, SCHEMA_LAW_REVISION,
    SCHEMA_ORDER_LAWS_REQUEST, SCHEMA_PROPOSITION, SCHEMA_PROPOSE_REVISION_REQUEST,
    SCHEMA_RATIFY_REQUEST, SCHEMA_REFERENCE_ACCEPTANCE, SCHEMA_REFERENCE_EVIDENCE,
    SCHEMA_REFERENCE_EVIDENCE_REQUEST, SCHEMA_REFERENCE_REQUEST, SCHEMA_RESTRICT_DOMAIN_REQUEST,
    SCHEMA_TRANSFER, SCHEMA_TRANSFER_REQUEST,
};
use serde_json::json;
use std::collections::BTreeMap;

/// 命题组件（P1 接入；纯算术，不替用户批准规律）。
pub struct PropositionComponents;

impl ComponentAdapter for PropositionComponents {
    fn component(&self) -> Component {
        Component {
            id: "proposition".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "proposition",
                    "define",
                    &[(
                        "request",
                        SCHEMA_DEFINE_REQUEST,
                        "id + statement + formula + domain + falsifier; status starts proposed, no payload read",
                    )],
                    ("proposition", SCHEMA_PROPOSITION, "normalized proposition (domain axes sorted/deduped)"),
                    true,
                    None,
                ),
                operation(
                    "proposition",
                    "attack",
                    &[(
                        "request",
                        SCHEMA_ATTACK_REQUEST,
                        "proposition + artifact + artifact_digest + measurement + expected + provenance",
                    )],
                    ("counterexample", SCHEMA_COUNTEREXAMPLE, "recomputable attack record (refuted / survived / undetermined)"),
                    true,
                    None,
                ),
                operation(
                    "proposition",
                    "transfer",
                    &[(
                        "request",
                        SCHEMA_TRANSFER_REQUEST,
                        "anchor + predicted + measured + optional uncertainty; deviation = |measured - predicted|",
                    )],
                    ("transfer", SCHEMA_TRANSFER, "anchor migration measurement (deviation + optional bound)"),
                    true,
                    None,
                ),
                operation(
                    "proposition",
                    "crystallize",
                    &[(
                        "request",
                        SCHEMA_CRYSTALLIZE_REQUEST,
                        "proposition + counterexamples + optional transfer; authority always proposal",
                    )],
                    ("law", SCHEMA_LAW, "crystallized law (supported / domain_restricted); needs surviving support"),
                    true,
                    None,
                ),
                operation(
                    "proposition",
                    "restrict_domain",
                    &[(
                        "request",
                        SCHEMA_RESTRICT_DOMAIN_REQUEST,
                        "refuted counterexample with object axes + surviving support inside the narrowed domain + provenance; subtraction is a conservative sub-domain",
                    )],
                    ("domain_restriction", SCHEMA_DOMAIN_RESTRICTION, "narrowed law proposal (domain_restricted) + original/restricted domains + preserved counterexample; authority always proposal"),
                    true,
                    None,
                ),
                operation(
                    "proposition",
                    "reference",
                    &[(
                        "request",
                        SCHEMA_REFERENCE_REQUEST,
                        "ratified law + provenance; requires user_ratified + transfer with uncertainty bound",
                    )],
                    ("law_reference", SCHEMA_LAW_REFERENCE, "downstream law reference (only when ratified with a bound)"),
                    true,
                    None,
                ),
                operation(
                    "proposition",
                    "ratify",
                    &[(
                        "request",
                        SCHEMA_RATIFY_REQUEST,
                        "ratified law + adjudicator + decision-record reference + code_version; records the user's approval as a self-digesting artifact bound to the law's canonical digest",
                    )],
                    ("law_ratification", SCHEMA_LAW_RATIFICATION, "auditable ratification artifact (law digest + adjudicator + record pointer); reference only accepts a matching artifact — the string authority no longer passes alone"),
                    true,
                    None,
                ),
                operation(
                    "proposition",
                    "accept_reference",
                    &[(
                        "request",
                        SCHEMA_ACCEPT_REFERENCE_REQUEST,
                        "law_reference + target proposition + provenance; accepted = law domain covers proposition domain",
                    )],
                    ("reference_acceptance", SCHEMA_REFERENCE_ACCEPTANCE, "domain-match acceptance (accepted recomputed; no extrapolation outside the law domain)"),
                    true,
                    None,
                ),
                operation(
                    "proposition",
                    "propose_revision",
                    &[(
                        "request",
                        SCHEMA_PROPOSE_REVISION_REQUEST,
                        "refuted counterexample + proposition + law ledger + enumeration budget + provenance; tier-leximax minimal retraction",
                    )],
                    ("law_revision", SCHEMA_LAW_REVISION, "law revision proposal (minimal retracted set recomputed; authority always proposal, ratification by user)"),
                    true,
                    None,
                ),
                operation(
                    "proposition",
                    "order_laws",
                    &[(
                        "request",
                        SCHEMA_ORDER_LAWS_REQUEST,
                        "law ledger + declared quality axes + declared domain widths + view + budgets + provenance; multi-axis Pareto, no total score",
                    )],
                    ("law_quality_order", SCHEMA_LAW_QUALITY_ORDER, "law-quality partial order (frontier/antichain/dominance recomputed; no scalar score, no ranking)"),
                    true,
                    None,
                ),
                operation(
                    "proposition",
                    "reference_evidence",
                    &[(
                        "request",
                        SCHEMA_REFERENCE_EVIDENCE_REQUEST,
                        "answerable envelope + evidence summary + reference supplies (accepted acceptance -> declared statistic) + provenance; reference fills missing statistics with a bound only",
                    )],
                    ("reference_evidence", SCHEMA_REFERENCE_EVIDENCE, "reference-supplied augmented evidence + envelope.assess verdict (undetermined -> answerable; no invented reading value)"),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "model execution".into(),
                "loading model payloads".into(),
                "executing forward passes".into(),
                "training".into(),
                "interpreting formula syntax (measurement is via the declared falsifier)".into(),
                "ratifying a law on the user's behalf (crystallize is always proposal)".into(),
                "emitting a law reference without a matching ratification artifact (the bare user_ratified string no longer passes)".into(),
                "approving a law on the user's behalf (ratify only records a named adjudication with its record pointer)".into(),
                "filling a missing uncertainty bound with zero".into(),
                "retracting a law on the user's behalf (propose_revision is always proposal)".into(),
                "emitting a scalar law-quality score or a law ranking (order_laws is a partial order only)".into(),
                "inventing a domain-width measure (domain_width readings are caller-declared)".into(),
                "inventing a reading value from a reference (reference_evidence supplies only the acceptance's uncertainty bound, value stays null)".into(),
                "overriding a direct measurement with a reference (reference_evidence fills absent statistics only)".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把 PropositionError 的三态语义映射到组件协议状态。
fn status_of(error: &PropositionError) -> ResultStatus {
    match error {
        PropositionError::Missing(_) => ResultStatus::NeedsInput,
        PropositionError::Invalid(_) => ResultStatus::Error,
        PropositionError::Undetermined(_) => ResultStatus::Undetermined,
        PropositionError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn code_of(error: &PropositionError) -> &'static str {
    match error {
        PropositionError::Missing(_) => "proposition_input_missing",
        PropositionError::Invalid(_) => "proposition_invalid",
        PropositionError::Undetermined(_) => "proposition_undetermined",
        PropositionError::NeedsBackend(_) => "proposition_backend_required",
    }
}

fn failure_of(operation: &Operation, error: PropositionError) -> OperationResult {
    failure(
        operation,
        status_of(&error),
        code_of(&error),
        "request",
        error.reason(),
        "supply the declared request field, complete the named measurement, or obtain user ratification",
    )
}

/// Invoke one proposition operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "proposition.define" => {
            let request = match parse::<DefineRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match define_proposition(request) {
                Ok(value) => ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "proposition.attack" => {
            let request = match parse::<AttackRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match attack_proposition(request) {
                Ok(value) => ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "proposition.transfer" => {
            let request = match parse::<TransferRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match transfer_law(request) {
                Ok(value) => ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "proposition.crystallize" => {
            let request = match parse::<CrystallizeRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match crystallize_law(request) {
                Ok(value) => ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "proposition.restrict_domain" => {
            let request = match parse::<RestrictDomainRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match restrict_domain(request) {
                Ok(value) => ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "proposition.reference" => {
            let request = match parse::<ReferenceRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match law_reference(request) {
                Ok(value) => ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "proposition.ratify" => {
            let request = match parse::<RatifyRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match ratify_law(request) {
                Ok(value) => ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "proposition.accept_reference" => {
            let request = match parse::<AcceptReferenceRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match accept_reference(request) {
                Ok(value) => ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "proposition.propose_revision" => {
            let request = match parse::<ProposeRevisionRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match propose_revision(request) {
                Ok(value) => ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "proposition.order_laws" => {
            let request = match parse::<OrderLawsRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match order_laws(request) {
                Ok(value) => ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "proposition.reference_evidence" => {
            let request = match parse::<ReferenceEvidenceRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match supply_reference_evidence(request) {
                Ok(value) => ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        other => failure(
            operation,
            ResultStatus::Error,
            "unknown_operation",
            "operation",
            format!("unknown proposition operation {other}"),
            "use a declared proposition operation",
        ),
    }
}