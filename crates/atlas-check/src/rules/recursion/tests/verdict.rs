//! 改进提案与裁决的正反例：越权与空证据要求即被拒。

use super::*;

fn improvement_verdict_value() -> Value {
    let request: atlas_recursion::GateProposalRequest = serde_json::from_value(json!({
        "proposal": {
            "schema": "atlas.improvement_proposal/1",
            "id": "imp1",
            "target": "kernel:recursion",
            "target_kind": "kernel",
            "claimed_effect": "faster fixpoint",
            "equivalence_risk": "may reorder actions",
            "evidence_requirements": ["equivalence.divergence"],
            "authority": "proposal",
            "provenance": "external:proposer#1"
        },
        "evidence": [{"requirement": "equivalence.divergence", "status": "satisfied", "reference": "session:artifacts/eq"}],
        "judge_false_accept": 0.02,
        "provenance": "recursion.gate_proposal#s1"
    }))
    .unwrap();
    serde_json::to_value(atlas_recursion::gate_proposal(request).unwrap()).unwrap()
}

#[test]
fn sound_improvement_verdict_passes() {
    assert!(super::check_improvement_verdict_sound(&improvement_verdict_value()).is_empty());
}

#[test]
fn tampered_improvement_verdict_value_fails() {
    let mut value = improvement_verdict_value();
    value["value"] = json!("rejected");
    let violations = super::check_improvement_verdict_sound(&value);
    assert!(violations.iter().any(|v| v.message.contains("复算")), "{violations:?}");
}

#[test]
fn improvement_verdict_claiming_execution_authority_fails() {
    let mut value = improvement_verdict_value();
    value["authority"] = json!("user_ratified");
    let violations = super::check_improvement_verdict_sound(&value);
    assert!(violations.iter().any(|v| v.message.contains("动作半环")), "{violations:?}");
}

#[test]
fn improvement_proposal_empty_requirements_fails() {
    let value = json!({
        "schema": "atlas.improvement_proposal/1",
        "id": "imp1", "target": "kernel", "target_kind": "kernel",
        "claimed_effect": "x", "equivalence_risk": "y",
        "evidence_requirements": [], "authority": "proposal", "provenance": "p"
    });
    let violations = super::check_improvement_proposal_sound(&value);
    assert!(violations.iter().any(|v| v.message.contains("evidence_requirements")), "{violations:?}");
}

