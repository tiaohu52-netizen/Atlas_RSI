use super::*;

fn proposal() -> ImprovementProposal {
    ImprovementProposal {
        schema: SCHEMA_IMPROVEMENT_PROPOSAL.into(),
        id: "imp1".into(),
        target: "kernel:recursion.next_round".into(),
        target_kind: TARGET_KERNEL.into(),
        claimed_effect: "faster fixpoint with identical gaps".into(),
        equivalence_risk: "may reorder actions".into(),
        evidence_requirements: vec!["equivalence.divergence".into(), "judge_calibration".into()],
        authority: IMPROVEMENT_AUTHORITY.into(),
        provenance: "external:proposer#1".into(),
    }
}

fn evidence(requirement: &str, status: &str) -> GateEvidence {
    GateEvidence {
        requirement: requirement.into(),
        status: status.into(),
        reference: format!("session:artifacts/{requirement}"),
    }
}

fn request(evidence: Vec<GateEvidence>) -> GateProposalRequest {
    GateProposalRequest {
        proposal: proposal(),
        evidence,
        judge_false_accept: Some(0.02),
        provenance: "recursion.gate_proposal#session1".into(),
    }
}

#[test]
fn all_evidence_satisfied_is_accepted_for_review() {
    let verdict = gate_proposal(request(vec![
        evidence("equivalence.divergence", EVIDENCE_SATISFIED),
        evidence("judge_calibration", EVIDENCE_SATISFIED),
    ]))
    .unwrap();
    assert_eq!(verdict.value, VERDICT_ACCEPTED_FOR_REVIEW);
    assert_eq!(verdict.authority, IMPROVEMENT_AUTHORITY);
    assert_eq!(verdict.uncertainty, Some(0.02));
    assert!(improvement_verdict_violations(&verdict).is_empty());
}

#[test]
fn missing_evidence_is_undetermined() {
    let verdict = gate_proposal(request(vec![evidence(
        "equivalence.divergence",
        EVIDENCE_SATISFIED,
    )]))
    .unwrap();
    assert_eq!(verdict.value, VERDICT_UNDETERMINED);
    assert_eq!(verdict.missing, vec!["judge_calibration".to_string()]);
}

#[test]
fn refuted_evidence_is_rejected() {
    let verdict = gate_proposal(request(vec![
        evidence("equivalence.divergence", EVIDENCE_REFUTED),
        evidence("judge_calibration", EVIDENCE_SATISFIED),
    ]))
    .unwrap();
    assert_eq!(verdict.value, VERDICT_REJECTED);
}

#[test]
fn no_evidence_is_undetermined_not_accepted() {
    let verdict = gate_proposal(request(vec![])).unwrap();
    assert_eq!(verdict.value, VERDICT_UNDETERMINED);
    assert_eq!(verdict.missing.len(), 2);
}

#[test]
fn uncertainty_is_preserved_not_filled() {
    let mut req = request(vec![
        evidence("equivalence.divergence", EVIDENCE_SATISFIED),
        evidence("judge_calibration", EVIDENCE_SATISFIED),
    ]);
    req.judge_false_accept = None;
    let verdict = gate_proposal(req).unwrap();
    assert_eq!(verdict.uncertainty, None);
}

#[test]
fn tampered_value_is_flagged() {
    let mut verdict = gate_proposal(request(vec![evidence(
        "equivalence.divergence",
        EVIDENCE_SATISFIED,
    )]))
    .unwrap();
    verdict.value = VERDICT_ACCEPTED_FOR_REVIEW.into();
    let violations = improvement_verdict_violations(&verdict);
    assert!(
        violations.iter().any(|v| v.contains("复算")),
        "{violations:?}"
    );
}

#[test]
fn broken_partition_is_flagged() {
    let mut verdict = gate_proposal(request(vec![
        evidence("equivalence.divergence", EVIDENCE_SATISFIED),
        evidence("judge_calibration", EVIDENCE_SATISFIED),
    ]))
    .unwrap();
    verdict.missing.push("judge_calibration".into());
    let violations = improvement_verdict_violations(&verdict);
    assert!(
        violations.iter().any(|v| v.contains("重叠")),
        "{violations:?}"
    );
}

#[test]
fn empty_requirements_is_error() {
    let mut req = request(vec![]);
    req.proposal.evidence_requirements = vec![];
    assert!(gate_proposal(req).is_err());
}

#[test]
fn proposal_claiming_execution_authority_is_flagged() {
    let mut p = proposal();
    p.authority = "user_ratified".into();
    let violations = improvement_proposal_violations(&p);
    assert!(
        violations.iter().any(|v| v.contains("动作半环断开")),
        "{violations:?}"
    );
}

#[test]
fn external_target_kind_is_valid() {
    let mut p = proposal();
    p.target_kind = TARGET_EXTERNAL.into();
    assert!(improvement_proposal_violations(&p).is_empty());
}
