use super::*;
use serde_json::json;

fn faces() -> InstrumentFaces {
    InstrumentFaces {
        schema: SCHEMA_INSTRUMENT_FACES.into(),
        catalog: json!({"components": ["proposition", "recursion"], "operations": 5}),
        formulas: vec!["f1".into(), "f2".into()],
        rules: vec!["proposition.sound".into(), "recursion.round_sound".into()],
        laws: vec!["law.p1".into()],
        compositions: vec!["comp.a".into()],
        kernel_version: "1".into(),
        code_version: "build-abc".into(),
    }
}

#[test]
fn compute_produces_valid_state() {
    let state = compute_instrument_state(&faces());
    let violations = instrument_state_violations(&state);
    assert!(violations.is_empty(), "{violations:?}");
    assert_eq!(state.kernel_version, "1");
    assert_eq!(state.code_version, "build-abc");
}

#[test]
fn compute_is_order_independent() {
    let mut reordered = faces();
    reordered.rules.reverse();
    reordered.laws.reverse();
    reordered.formulas.reverse();
    reordered.compositions.reverse();
    assert_eq!(
        compute_instrument_state(&faces()),
        compute_instrument_state(&reordered)
    );
}

#[test]
fn changing_catalog_only_changes_catalog_digest() {
    let a = compute_instrument_state(&faces());
    let mut other = faces();
    other.catalog = json!({"components": ["proposition"], "operations": 3});
    let b = compute_instrument_state(&other);
    assert_ne!(a.catalog_digest, b.catalog_digest);
    assert_eq!(a.formula_digest, b.formula_digest);
    assert_eq!(a.rule_digest, b.rule_digest);
    assert_eq!(instrument_delta(&a, &b), vec!["catalog_digest".to_string()]);
}

#[test]
fn delta_lists_all_changed_faces() {
    let a = compute_instrument_state(&faces());
    let mut other = faces();
    other.rules.push("recursion.transition_sound".into());
    other.code_version = "build-def".into();
    let b = compute_instrument_state(&other);
    let delta = instrument_delta(&a, &b);
    assert_eq!(
        delta,
        vec!["rule_digest".to_string(), "code_version".to_string()]
    );
}

#[test]
fn delta_empty_for_identical_instrument() {
    let a = compute_instrument_state(&faces());
    let b = compute_instrument_state(&faces());
    assert!(instrument_delta(&a, &b).is_empty());
}

#[test]
fn empty_libraries_are_honest_not_zero_filled() {
    let mut empty = faces();
    empty.formulas.clear();
    empty.rules.clear();
    empty.laws.clear();
    empty.compositions.clear();
    let state = compute_instrument_state(&empty);
    // 空库给出空内容的真实摘要，仍是合法 sha256，不补 0、不报错。
    assert!(instrument_state_violations(&state).is_empty());
    assert!(state.formula_digest.starts_with("sha256:"));
}

#[test]
fn tampered_digest_is_flagged() {
    let mut state = compute_instrument_state(&faces());
    state.rule_digest = "not-a-digest".into();
    let violations = instrument_state_violations(&state);
    assert!(
        violations.iter().any(|v| v.contains("rule_digest")),
        "{violations:?}"
    );
}

#[test]
fn empty_version_is_flagged() {
    let mut state = compute_instrument_state(&faces());
    state.code_version = " ".into();
    let violations = instrument_state_violations(&state);
    assert!(
        violations.iter().any(|v| v.contains("code_version")),
        "{violations:?}"
    );
}

#[test]
fn null_catalog_face_is_flagged() {
    let mut f = faces();
    f.catalog = Value::Null;
    let violations = instrument_faces_violations(&f);
    assert!(
        violations.iter().any(|v| v.contains("catalog")),
        "{violations:?}"
    );
}

fn artifact(id: &str, kind: &str, requires: &[&str]) -> ArtifactDependency {
    ArtifactDependency {
        id: id.into(),
        kind: kind.into(),
        requires: requires.iter().map(|s| s.to_string()).collect(),
    }
}

fn rule_changed_state() -> InstrumentState {
    let mut f = faces();
    f.rules.push("recursion.transition_sound".into());
    compute_instrument_state(&f)
}

fn invalidation_request(
    before: InstrumentState,
    after: InstrumentState,
    artifacts: Vec<ArtifactDependency>,
) -> InvalidationRequest {
    InvalidationRequest {
        before,
        after,
        artifacts,
        provenance: "p7.cascade".into(),
    }
}

#[test]
fn changed_face_invalidates_only_its_dependents() {
    let before = compute_instrument_state(&faces());
    let after = rule_changed_state();
    let req = invalidation_request(
        before,
        after,
        vec![
            artifact("check_1", "check_report", &["rule_digest"]),
            artifact("plan_1", "plan_cache", &["catalog_digest"]),
        ],
    );
    let report = invalidate_instrument(req).expect("produces cascade");
    assert_eq!(report.delta, vec!["rule_digest"]);
    assert_eq!(report.invalidated, vec!["check_1"]);
    assert_eq!(report.retained, vec!["plan_1"]);
    assert!(instrument_invalidation_violations(&report).is_empty());
}

#[test]
fn code_version_change_invalidates_artifacts_requiring_it() {
    let before = compute_instrument_state(&faces());
    let mut f = faces();
    f.code_version = "build-def".into();
    let after = compute_instrument_state(&f);
    let req = invalidation_request(
        before,
        after,
        vec![
            artifact("cache_all", "plan_cache", &["code_version"]),
            artifact("law_only", "law_validity", &["law_registry_digest"]),
        ],
    );
    let report = invalidate_instrument(req).expect("produces cascade");
    assert_eq!(report.invalidated, vec!["cache_all"]);
    assert_eq!(report.retained, vec!["law_only"]);
}

#[test]
fn unchanged_instrument_retains_all() {
    let state = compute_instrument_state(&faces());
    let req = invalidation_request(
        state.clone(),
        state,
        vec![artifact(
            "plan_1",
            "plan_cache",
            &["catalog_digest", "formula_digest"],
        )],
    );
    let report = invalidate_instrument(req).expect("produces cascade");
    assert!(report.delta.is_empty());
    assert!(report.invalidated.is_empty());
    assert_eq!(report.retained, vec!["plan_1"]);
}

#[test]
fn multi_face_dependency_invalidates_if_any_changes() {
    let before = compute_instrument_state(&faces());
    let mut f = faces();
    f.formulas.push("f3".into());
    let after = compute_instrument_state(&f);
    let req = invalidation_request(
        before,
        after,
        vec![artifact(
            "closure_1",
            "closure_witness",
            &["catalog_digest", "formula_digest"],
        )],
    );
    let report = invalidate_instrument(req).expect("produces cascade");
    assert_eq!(report.invalidated, vec!["closure_1"]);
}

#[test]
fn empty_artifacts_is_valid() {
    let before = compute_instrument_state(&faces());
    let after = rule_changed_state();
    let req = invalidation_request(before, after, vec![]);
    let report = invalidate_instrument(req).expect("produces cascade");
    assert_eq!(report.delta, vec!["rule_digest"]);
    assert!(report.invalidated.is_empty());
    assert!(report.retained.is_empty());
}

#[test]
fn unknown_required_face_is_error() {
    let state = compute_instrument_state(&faces());
    let req = invalidation_request(
        state.clone(),
        state,
        vec![artifact("plan_1", "plan_cache", &["bogus_face"])],
    );
    assert!(invalidate_instrument(req).is_err());
}

#[test]
fn empty_requires_is_error() {
    let state = compute_instrument_state(&faces());
    let req = invalidation_request(
        state.clone(),
        state,
        vec![artifact("plan_1", "plan_cache", &[])],
    );
    assert!(invalidate_instrument(req).is_err());
}

#[test]
fn duplicate_artifact_id_is_error() {
    let state = compute_instrument_state(&faces());
    let req = invalidation_request(
        state.clone(),
        state,
        vec![
            artifact("plan_1", "plan_cache", &["catalog_digest"]),
            artifact("plan_1", "plan_cache", &["formula_digest"]),
        ],
    );
    assert!(invalidate_instrument(req).is_err());
}

#[test]
fn tampered_invalidated_is_flagged() {
    let before = compute_instrument_state(&faces());
    let after = rule_changed_state();
    let req = invalidation_request(
        before,
        after,
        vec![artifact("check_1", "check_report", &["rule_digest"])],
    );
    let mut report = invalidate_instrument(req).expect("produces cascade");
    report.invalidated = vec![];
    let violations = instrument_invalidation_violations(&report);
    assert!(
        violations.iter().any(|v| v.contains("失效级联复算")),
        "{violations:?}"
    );
}

#[test]
fn tampered_delta_is_flagged() {
    let before = compute_instrument_state(&faces());
    let after = rule_changed_state();
    let req = invalidation_request(
        before,
        after,
        vec![artifact("check_1", "check_report", &["rule_digest"])],
    );
    let mut report = invalidate_instrument(req).expect("produces cascade");
    report.delta = vec![];
    let violations = instrument_invalidation_violations(&report);
    assert!(
        violations
            .iter()
            .any(|v| v.contains("instrument_delta 复算")),
        "{violations:?}"
    );
}
