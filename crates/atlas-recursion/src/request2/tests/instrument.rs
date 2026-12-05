//! 仪器失效级联（R4）的测试：版本或规则面变化触发重验，缺层则安静。

use super::*;

#[test]
fn instrument_change_produces_revalidate_action() {
    let (prior, current) = r4_pair("build-a", "build-b");
    let report = next_round_2(Some(&prior), &current);
    assert!(!report.convergence.converged);
    assert!(report
        .gaps
        .iter()
        .any(|g| g.kind == "instrument_changed" && g.subject == "instrument:self"));
    assert!(report
        .actions
        .iter()
        .any(|a| a.kind == "revalidate_instrument" && a.subject == "instrument:self"));
    assert!(recursion_violations_2(&report).is_empty());
}

#[test]
fn stable_instrument_is_quiet() {
    let (prior, current) = r4_pair("build-a", "build-a");
    let report = next_round_2(Some(&prior), &current);
    assert!(report.convergence.converged);
    assert!(report.gaps.is_empty());
    assert!(recursion_violations_2(&report).is_empty());
}

#[test]
fn first_round_instrument_is_quiet() {
    let mut current = request(&["R4"]);
    current.instrument = Some(instrument("build-a"));
    let report = next_round_2(None, &current);
    assert!(report.convergence.converged);
    assert!(!report.gaps.iter().any(|g| g.kind == "instrument_changed"));
}

#[test]
fn instrument_change_without_r4_layer_is_quiet() {
    let (prior, mut current) = r4_pair("build-a", "build-b");
    current.layers = vec!["R0".into()];
    let report = next_round_2(Some(&prior), &current);
    assert!(!report.gaps.iter().any(|g| g.kind == "instrument_changed"));
    assert!(!report
        .actions
        .iter()
        .any(|a| a.kind == "revalidate_instrument"));
}

#[test]
fn absent_instrument_is_quiet() {
    let prior = request(&["R4"]);
    let mut current = request(&["R4"]);
    current.round = 2;
    current.prior_report = Some(format!("sha256:{}", "0".repeat(64)));
    let report = next_round_2(Some(&prior), &current);
    assert!(report.convergence.converged);
    assert!(!report.gaps.iter().any(|g| g.kind == "instrument_changed"));
}

#[test]
fn rule_face_change_also_triggers_revalidate() {
    let (prior, mut current) = r4_pair("build-a", "build-a");
    let mut faces = InstrumentFaces {
        schema: SCHEMA_INSTRUMENT_FACES.into(),
        catalog: serde_json::json!({"components": ["proposition"]}),
        formulas: vec!["f1".into()],
        rules: vec!["proposition.sound".into()],
        laws: vec![],
        compositions: vec![],
        kernel_version: "1".into(),
        code_version: "build-a".into(),
    };
    faces.rules.push("recursion.transition_sound".into());
    current.instrument = Some(compute_instrument_state(&faces));
    let report = next_round_2(Some(&prior), &current);
    assert!(report.gaps.iter().any(|g| g.kind == "instrument_changed"));
    assert!(report.gaps.iter().any(|g| g.detail.contains("rule_digest")));
    assert!(recursion_violations_2(&report).is_empty());
}

#[test]
fn tampered_r4_report_is_flagged_by_recompute() {
    let (prior, current) = r4_pair("build-a", "build-b");
    let mut report = next_round_2(Some(&prior), &current);
    report.gaps.retain(|g| g.kind != "instrument_changed");
    let violations = recursion_violations_2(&report);
    assert!(
        violations.iter().any(|v| v.contains("复算")),
        "{violations:?}"
    );
}
