//! 义务台账与证据校验：从声明派生义务、校验证据、判定下一状态。
//!
//! 义务按声明派生，缺证据即未闭合；证据校验不采信声明的结论，只看字段本身。

use std::collections::BTreeMap;

use atlas_core::OpenName;
use atlas_handcalc_contract::*;
use atlas_process::{
    ExplanationObligation, ObligationLedger, SCHEMA_EXPLANATION_OBLIGATION,
    SCHEMA_OBLIGATION_LEDGER,
};
use serde_json::{Map, Value};

use crate::store;
pub(super) fn build_ledger(request: &HandcalcOpenRequest) -> Result<ObligationLedger, HandcalcError> {
    if let Some(ledger) = &request.ledger {
        if ledger.schema != SCHEMA_OBLIGATION_LEDGER {
            return Err(HandcalcError::Usage(format!(
                "ledger.schema 必须是 {SCHEMA_OBLIGATION_LEDGER}"
            )));
        }
        if ledger.obligations.is_empty() {
            return Err(HandcalcError::Usage(
                "义务台账为空：至少要有一条义务".into(),
            ));
        }
        return Ok(ledger.clone());
    }
    let requirement = request.required_evidence.clone().unwrap_or_default();
    let candidate_digest = request.claim.candidate_digest.clone().unwrap_or_else(|| {
        store::digest_value(&serde_json::json!({
            "statement": request.claim.statement,
            "subject_id": request.claim.subject_id,
        }))
    });
    let obligation = ExplanationObligation {
        schema: SCHEMA_EXPLANATION_OBLIGATION.into(),
        id: PRIMARY_OBLIGATION_ID.into(),
        subject_id: request.claim.subject_id.clone(),
        proposition_kind: OpenName::new(request.claim.proposition_kind.clone()),
        owner: "handcalc".into(),
        candidate_digest,
        required_evidence: requirement.to_required(),
        evidence_bindings: BTreeMap::new(),
        verifier_refs: Vec::new(),
        dependency_obligation_refs: Vec::new(),
        counterexample_refs: Vec::new(),
        unavailable_authority: Vec::new(),
        unresolved: Vec::new(),
        status: "open".into(),
        unlock_condition: Some("声明闭合条件并补齐声明过的证据后，这条义务才能局部闭合".into()),
        provenance: Map::new(),
    };
    Ok(ObligationLedger {
        schema: SCHEMA_OBLIGATION_LEDGER.into(),
        obligations: vec![obligation],
    })
}

/// Validate one evidence record against the evidence contract.
pub(super) fn validate_evidence(evidence: &HandcalcEvidence, loop_id: &str) -> Result<(), HandcalcError> {
    if evidence.schema != SCHEMA_HANDCALC_EVIDENCE {
        return Err(HandcalcError::Usage(format!(
            "evidence.schema 必须是 {SCHEMA_HANDCALC_EVIDENCE}"
        )));
    }
    if evidence.loop_id != loop_id {
        return Err(HandcalcError::Usage(format!(
            "证据的 loop_id 是 {}，与当前 loop {loop_id} 不一致",
            evidence.loop_id
        )));
    }
    if !atlas_session::ENTRY_STATUSES.contains(&evidence.status.as_str()) {
        return Err(HandcalcError::Usage(format!(
            "证据 status {} 不在 {:?}",
            evidence.status, atlas_session::ENTRY_STATUSES
        )));
    }
    if !EDGE_KINDS.contains(&evidence.edge_kind.as_str()) {
        return Err(HandcalcError::Usage(format!(
            "证据 edge_kind {} 不在 {:?}",
            evidence.edge_kind, EDGE_KINDS
        )));
    }
    if evidence.producer.kind != "external" {
        return Err(HandcalcError::Usage(
            "producer.kind 只能是 external：手算证据的来源必须写明".into(),
        ));
    }
    if evidence.atlas_computed {
        return Err(HandcalcError::Usage(
            "atlas_computed 必须是 false：手算证据不得声称由 Atlas 算出".into(),
        ));
    }
    if evidence.status == "ok" && evidence.value.is_none() {
        return Err(HandcalcError::Usage(
            "status=ok 必须带 value：闭合必须有读数".into(),
        ));
    }
    if evidence.status != "ok" && evidence.value.is_some() {
        return Err(HandcalcError::Usage(
            "status 不等于 ok 时不得带 value：缺失不许折叠成 ok".into(),
        ));
    }
    if evidence.status != "ok" && evidence.unresolved.is_empty() {
        return Err(HandcalcError::Usage(
            "status 不等于 ok 时必须有非空 unresolved：缺失必须显式写出".into(),
        ));
    }
    if evidence.edge_kind == "comparison" && evidence.condition.reference.is_none() {
        return Err(HandcalcError::Usage(
            "comparison 证据必须带 condition.reference：比较必须写明被比较对象".into(),
        ));
    }
    Ok(())
}

/// Parse the declaration written into a declaration edge.
pub(super) fn parse_declaration(value: &Value) -> Result<HandcalcRequiredEvidence, HandcalcError> {
    let declared = value
        .get("required_evidence")
        .cloned()
        .ok_or_else(|| {
            HandcalcError::Usage(
                "声明证据的 value 必须含 required_evidence：先声明什么算闭合".into(),
            )
        })?;
    let parsed: HandcalcRequiredEvidence = serde_json::from_value(declared)
        .map_err(|error| HandcalcError::Usage(format!("required_evidence 不符合契约：{error}")))?;
    if parsed.is_empty() {
        return Err(HandcalcError::Usage(
            "required_evidence 不能全空：什么算闭合必须写出来".into(),
        ));
    }
    Ok(parsed)
}

/// Loop status after a mutation.
pub(super) fn next_status(manifest: &HandcalcLoop, edges: &[HandcalcEdge]) -> String {
    let budget_blocked = manifest.budget.used_steps >= manifest.budget.max_steps
        || manifest.budget.used_revisions >= manifest.budget.max_revisions;
    if budget_blocked && !edges.is_empty() {
        return "budget_exhausted".into();
    }
    if manifest.status == "narrowed" {
        return "narrowed".into();
    }
    "open".into()
}
