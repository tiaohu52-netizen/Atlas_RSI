use super::tests_support::complete_definition;
use super::*;

#[test]
fn define_keeps_definition_and_never_executes() {
    let plan = complete_definition().define();
    assert_eq!(plan.schema, SCHEMA_PLAN);
    assert_eq!(plan.status, "defined");
    assert_eq!(plan.execution, "not_started");
    assert!(plan.issues.is_empty());
    let roundtrip: ExperimentPlan =
        serde_json::from_str(&serde_json::to_string(&plan).unwrap()).unwrap();
    assert_eq!(roundtrip, plan);
}

#[test]
fn plan_accepts_a_complete_preregistration() {
    let plan = ExperimentPlan::plan(complete_definition());
    assert_eq!(plan.status, "defined", "{:?}", plan.issues);
    assert!(plan.issues.is_empty());
}

#[test]
fn plan_rejects_missing_negative_controls() {
    let mut d = complete_definition();
    d.negative_controls.clear();
    let plan = ExperimentPlan::plan(d);
    assert_eq!(plan.status, "invalid");
    assert!(plan.issues.iter().any(|i| i.code == "no_negative_controls"));
}

#[test]
fn plan_rejects_control_without_target() {
    let mut d = complete_definition();
    d.arms[2].control_of = None;
    let plan = ExperimentPlan::plan(d);
    assert_eq!(plan.status, "invalid");
    assert!(plan.issues.iter().any(|i| i.code == "control_not_marked"));
}

#[test]
fn plan_rejects_missing_held_out_split() {
    let mut d = complete_definition();
    for split in &mut d.splits {
        split.held_out = false;
    }
    let plan = ExperimentPlan::plan(d);
    assert!(plan.issues.iter().any(|i| i.code == "no_held_out"));
}

#[test]
fn plan_rejects_two_primary_statistics() {
    let mut d = complete_definition();
    d.statistics.push(Statistic { name: "second".into(), role: "primary".into(), unit: None });
    let plan = ExperimentPlan::plan(d);
    assert!(plan.issues.iter().any(|i| i.code == "primary_statistic_count"));
}

#[test]
fn missing_access_lowers_status_but_preserves_definition() {
    let mut d = complete_definition();
    d.model.access.clear();
    let plan = ExperimentPlan::plan(d);
    assert_eq!(plan.status, "needs_backend");
    assert_eq!(plan.definition.candidates.len(), 2);
    assert!(plan.issues.iter().any(|i| i.code == "needs_backend"));
}
