use super::*;

fn candidate(status: &str) -> MechanismCandidate {
    MechanismCandidate {
        schema: SCHEMA_MECHANISM_CANDIDATE.into(),
        model: "synth:copy".into(),
        claim: "head carries copy".into(),
        target: "head".into(),
        control: Some("mlp".into()),
        effect: 1.0,
        control_effect: Some(0.0),
        unit: "nat/token".into(),
        evidence: vec!["run.json".into()],
        status: status.into(),
        reason: None,
        meta: BTreeMap::new(),
    }
}

#[test]
fn supported_candidate_needs_a_control_and_evidence() {
    assert!(candidate("supported").validate().is_empty());
    let mut no_control = candidate("supported");
    no_control.control = None;
    no_control.control_effect = None;
    assert!(no_control.validate().iter().any(|item| item.contains("control")));
    let mut no_evidence = candidate("supported");
    no_evidence.evidence.clear();
    assert!(no_evidence.validate().iter().any(|item| item.contains("evidence")));
    let mut weak = candidate("supported");
    weak.control_effect = Some(2.0);
    assert!(weak.validate().iter().any(|item| item.contains("|effect|")));
}

#[test]
fn undetermined_candidate_needs_a_reason() {
    let mut item = candidate("undetermined");
    item.reason = None;
    assert!(item.validate().iter().any(|item| item.contains("reason")));
    item.reason = Some("control not separated".into());
    assert!(item.validate().is_empty());
}
