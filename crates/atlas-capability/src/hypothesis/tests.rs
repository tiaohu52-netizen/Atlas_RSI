use super::*;

fn request() -> HypothesizeRequest {
    HypothesizeRequest {
        id: "h1".into(),
        phenomenon: "head0 ablation drops induction score".into(),
        control: "random head ablation".into(),
        counterfactual_prediction: "restoring head0 recovers the score".into(),
        pending_l1: vec![],
        falsifiable_condition: "restore head0 and score stays low".into(),
        alternative_explanations: vec!["distributed redundancy".into()],
        structure_ref: "crystal:induction_circuit".into(),
        structural_basis_stable: true,
        provenance: "capability.hypothesize#session1".into(),
    }
}

#[test]
fn stable_no_pending_is_testable() {
    let h = hypothesize(request()).unwrap();
    assert_eq!(h.status, HYPOTHESIS_TESTABLE);
    assert_eq!(h.authority, HYPOTHESIS_AUTHORITY);
    assert!(semantic_hypothesis_violations(&h).is_empty());
}

#[test]
fn stable_with_pending_is_proposed() {
    let mut req = request();
    req.pending_l1 = vec!["head0_output_norm".into()];
    let h = hypothesize(req).unwrap();
    assert_eq!(h.status, HYPOTHESIS_PROPOSED);
}

#[test]
fn unstable_structure_is_premature() {
    let mut req = request();
    req.structural_basis_stable = false;
    let h = hypothesize(req).unwrap();
    assert_eq!(h.status, HYPOTHESIS_PREMATURE);
    assert!(semantic_hypothesis_violations(&h).is_empty());
}

#[test]
fn unstable_cannot_masquerade_as_testable() {
    let mut req = request();
    req.structural_basis_stable = false;
    let mut h = hypothesize(req).unwrap();
    h.status = HYPOTHESIS_TESTABLE.into();
    let violations = semantic_hypothesis_violations(&h);
    assert!(violations.iter().any(|v| v.contains("重算")), "{violations:?}");
}

#[test]
fn authority_other_than_proposal_is_flagged() {
    let mut h = hypothesize(request()).unwrap();
    h.authority = "confirmed".into();
    let violations = semantic_hypothesis_violations(&h);
    assert!(violations.iter().any(|v| v.contains("不得冒充新发现")), "{violations:?}");
}

#[test]
fn empty_structure_ref_is_error() {
    let mut req = request();
    req.structure_ref = " ".into();
    assert!(hypothesize(req).is_err());
}

#[test]
fn empty_phenomenon_is_error() {
    let mut req = request();
    req.phenomenon = String::new();
    assert!(hypothesize(req).is_err());
}

#[test]
fn blank_pending_l1_does_not_block_testable() {
    let mut req = request();
    req.pending_l1 = vec!["  ".into()];
    let h = hypothesize(req).unwrap();
    assert_eq!(h.status, HYPOTHESIS_TESTABLE);
}