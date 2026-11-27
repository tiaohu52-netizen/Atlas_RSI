use super::*;
use crate::{SCHEMA_IMPROVEMENT_PROPOSAL, SCHEMA_INSTRUMENT_STATE, TARGET_EXTERNAL};

fn proposal(target_kind: &str) -> ImprovementProposal {
    ImprovementProposal {
        schema: SCHEMA_IMPROVEMENT_PROPOSAL.into(),
        id: "imp.kernel.1".into(),
        target: "atlas-compute".into(),
        target_kind: target_kind.into(),
        claimed_effect: "共享方差核减少重复传播".into(),
        equivalence_risk: "可能改变既有 sd 读数".into(),
        evidence_requirements: vec!["divergence".into(), "calibration".into()],
        authority: IMPROVEMENT_AUTHORITY.into(),
        provenance: "test:improve".into(),
    }
}

fn instrument(code_version: &str) -> InstrumentState {
    InstrumentState {
        schema: SCHEMA_INSTRUMENT_STATE.into(),
        catalog_digest: crate::contract::sha256_text("catalog-a"),
        formula_digest: crate::contract::sha256_text("formula-a"),
        rule_digest: crate::contract::sha256_text("rule-a"),
        law_registry_digest: crate::contract::sha256_text("law-a"),
        composition_digest: crate::contract::sha256_text("composition-a"),
        kernel_version: "k1".into(),
        code_version: code_version.into(),
    }
}

fn stage_evidence(stage: &str, status: &str, reference: &str) -> StageEvidence {
    StageEvidence {
        stage: stage.into(),
        status: status.into(),
        reference: reference.into(),
    }
}

fn full_evidence() -> Vec<StageEvidence> {
    vec![
        stage_evidence(
            STAGE_DIVERGENCE,
            EVIDENCE_SATISFIED,
            "artifact:divergence.1",
        ),
        stage_evidence(
            STAGE_CALIBRATION,
            EVIDENCE_SATISFIED,
            "artifact:calibration.1",
        ),
        stage_evidence(STAGE_GATE, EVIDENCE_SATISFIED, "artifact:verdict.1"),
        stage_evidence(
            STAGE_INVALIDATION,
            EVIDENCE_SATISFIED,
            "artifact:invalidation.1",
        ),
        stage_evidence(
            STAGE_REVALIDATION,
            EVIDENCE_SATISFIED,
            "artifact:instrument.2",
        ),
    ]
}

fn ratification(approved: bool, code_version: &str) -> Ratification {
    Ratification {
        approved,
        adjudicator: "user".into(),
        code_version: code_version.into(),
        reference: "record:ratification.1".into(),
    }
}

fn request(evidence: Vec<StageEvidence>, record: Option<Ratification>) -> KernelImproveRequest {
    KernelImproveRequest {
        schema: SCHEMA_KERNEL_IMPROVE_REQUEST.into(),
        proposal: proposal(TARGET_KERNEL),
        instrument: instrument("v1"),
        evidence,
        ratification: record,
        provenance: "test:improve".into(),
    }
}

fn report(evidence: Vec<StageEvidence>, record: Option<Ratification>) -> KernelImprovementPlan {
    improve_kernel(request(evidence, record)).expect("编排应当成功")
}

fn line<'a>(plan: &'a KernelImprovementPlan, name: &str) -> &'a StageLine {
    plan.stages
        .iter()
        .find(|item| item.stage == name)
        .expect("阶段应当存在")
}

#[test]
fn fresh_proposal_stops_at_the_first_missing_evidence() {
    let plan = report(Vec::new(), None);
    assert_eq!(line(&plan, STAGE_PROPOSAL).status, EVIDENCE_SATISFIED);
    assert_eq!(line(&plan, STAGE_DIVERGENCE).status, EVIDENCE_MISSING);
    assert_eq!(line(&plan, STAGE_CALIBRATION).status, STAGE_BLOCKED);
    assert_eq!(plan.next_stage, STAGE_DIVERGENCE);
    assert!(!plan.complete);
    assert_eq!(plan.authority, IMPROVEMENT_AUTHORITY);
    assert_eq!(
        plan.action_boundary,
        vec![
            STAGE_PROPOSAL.to_string(),
            STAGE_RATIFICATION.to_string(),
            STAGE_CODE_VERSION.to_string()
        ]
    );
    assert!(kernel_improvement_plan_violations(&plan).is_empty());
}

#[test]
fn complete_evidence_and_ratification_close_the_loop() {
    let plan = report(full_evidence(), Some(ratification(true, "v2")));
    assert!(plan.complete);
    assert_eq!(plan.next_stage, "");
    assert!(plan
        .stages
        .iter()
        .all(|item| item.status == EVIDENCE_SATISFIED));
    assert_eq!(line(&plan, STAGE_CODE_VERSION).executor, EXECUTOR_USER);
    assert_eq!(line(&plan, STAGE_GATE).handler, "recursion.gate_proposal");
    assert!(kernel_improvement_plan_violations(&plan).is_empty());
}

#[test]
fn a_missing_stage_blocks_later_claims_without_rewriting_them() {
    let mut evidence = full_evidence();
    evidence[0] = stage_evidence(STAGE_DIVERGENCE, EVIDENCE_MISSING, "");
    let plan = report(evidence, Some(ratification(true, "v2")));
    assert_eq!(line(&plan, STAGE_DIVERGENCE).status, EVIDENCE_MISSING);
    let gate = line(&plan, STAGE_GATE);
    assert_eq!(gate.declared_status, EVIDENCE_SATISFIED);
    assert_eq!(gate.status, STAGE_BLOCKED);
    assert!(gate.reason.contains(STAGE_DIVERGENCE));
    assert_eq!(plan.next_stage, STAGE_DIVERGENCE);
    assert!(!plan.complete);
}

#[test]
fn evidence_without_a_reference_is_downgraded_to_missing() {
    let evidence = vec![stage_evidence(STAGE_DIVERGENCE, EVIDENCE_SATISFIED, "  ")];
    let plan = report(evidence, None);
    let divergence = line(&plan, STAGE_DIVERGENCE);
    assert_eq!(divergence.declared_status, EVIDENCE_MISSING);
    assert_eq!(divergence.status, EVIDENCE_MISSING);
    assert!(divergence.reason.contains("证据指针"));
}

#[test]
fn unchanged_code_version_is_refuted_not_an_improvement() {
    let plan = report(full_evidence(), Some(ratification(true, "v1")));
    let version = line(&plan, STAGE_CODE_VERSION);
    assert_eq!(version.status, EVIDENCE_REFUTED);
    assert!(version.reason.contains("不是新版本"));
    assert_eq!(line(&plan, STAGE_INVALIDATION).status, STAGE_BLOCKED);
    assert!(!plan.complete);
}

#[test]
fn user_rejection_refutes_ratification() {
    let plan = report(full_evidence(), Some(ratification(false, "v2")));
    assert_eq!(line(&plan, STAGE_RATIFICATION).status, EVIDENCE_REFUTED);
    assert_eq!(line(&plan, STAGE_CODE_VERSION).status, STAGE_BLOCKED);
    assert_eq!(plan.next_stage, STAGE_RATIFICATION);
}

#[test]
fn missing_ratification_is_not_approved() {
    let plan = report(full_evidence(), None);
    assert_eq!(line(&plan, STAGE_RATIFICATION).status, EVIDENCE_MISSING);
    assert_eq!(line(&plan, STAGE_CODE_VERSION).status, STAGE_BLOCKED);
    assert!(!plan.complete);
}

#[test]
fn ratification_without_adjudicator_is_not_approval() {
    let mut record = ratification(true, "v2");
    record.adjudicator = " ".into();
    let plan = report(full_evidence(), Some(record));
    assert_eq!(line(&plan, STAGE_RATIFICATION).status, EVIDENCE_MISSING);
}

#[test]
fn external_target_kind_is_refuted_at_the_proposal_stage() {
    let mut req = request(full_evidence(), Some(ratification(true, "v2")));
    req.proposal = proposal(TARGET_EXTERNAL);
    let plan = improve_kernel(req).expect("编排应当成功");
    assert_eq!(line(&plan, STAGE_PROPOSAL).status, EVIDENCE_REFUTED);
    assert_eq!(plan.next_stage, STAGE_PROPOSAL);
    assert!(plan
        .stages
        .iter()
        .skip(1)
        .all(|item| item.status == STAGE_BLOCKED));
}

#[test]
fn refuted_divergence_blocks_the_gate() {
    let mut evidence = full_evidence();
    evidence[0] = stage_evidence(
        STAGE_DIVERGENCE,
        EVIDENCE_REFUTED,
        "artifact:divergence.bad",
    );
    let plan = report(evidence, Some(ratification(true, "v2")));
    assert_eq!(line(&plan, STAGE_DIVERGENCE).status, EVIDENCE_REFUTED);
    assert_eq!(line(&plan, STAGE_GATE).status, STAGE_BLOCKED);
}

#[test]
fn ratification_cannot_be_declared_through_evidence() {
    let mut evidence = full_evidence();
    evidence.push(stage_evidence(
        STAGE_RATIFICATION,
        EVIDENCE_SATISFIED,
        "artifact:fake",
    ));
    let error = improve_kernel(request(evidence, None)).expect_err("两个事实源必须被拒");
    assert!(error.reason().contains("ratification"));
}

#[test]
fn unknown_stage_is_refused() {
    let evidence = vec![stage_evidence("teleport", EVIDENCE_SATISFIED, "artifact:x")];
    assert!(improve_kernel(request(evidence, None)).is_err());
}

#[test]
fn duplicate_stage_evidence_is_refused() {
    let evidence = vec![
        stage_evidence(STAGE_DIVERGENCE, EVIDENCE_SATISFIED, "artifact:a"),
        stage_evidence(STAGE_DIVERGENCE, EVIDENCE_SATISFIED, "artifact:b"),
    ];
    let error = improve_kernel(request(evidence, None)).expect_err("重复证据必须被拒");
    assert!(error.reason().contains("重复"));
}

#[test]
fn tampered_stage_status_is_violations() {
    let mut plan = report(Vec::new(), None);
    plan.stages[1].status = EVIDENCE_SATISFIED.into();
    assert!(kernel_improvement_plan_violations(&plan)
        .iter()
        .any(|item| item.contains("stages")));
}

#[test]
fn tampered_next_stage_is_violations() {
    let mut plan = report(Vec::new(), None);
    plan.next_stage = STAGE_REVALIDATION.into();
    assert!(kernel_improvement_plan_violations(&plan)
        .iter()
        .any(|item| item.contains("next_stage")));
}

#[test]
fn flipped_complete_is_violations() {
    let mut plan = report(Vec::new(), None);
    plan.complete = true;
    assert!(kernel_improvement_plan_violations(&plan)
        .iter()
        .any(|item| item.contains("complete")));
}

#[test]
fn escalated_authority_is_violations() {
    let mut plan = report(full_evidence(), Some(ratification(true, "v2")));
    plan.authority = "user_ratified".into();
    assert!(kernel_improvement_plan_violations(&plan)
        .iter()
        .any(|item| item.contains("authority")));
}

#[test]
fn hidden_action_boundary_is_violations() {
    let mut plan = report(full_evidence(), Some(ratification(true, "v2")));
    plan.action_boundary.clear();
    assert!(kernel_improvement_plan_violations(&plan)
        .iter()
        .any(|item| item.contains("action_boundary")));
}
