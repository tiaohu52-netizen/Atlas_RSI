//! 递归轮次报告的正反例：内核产物通过、手改动作与无证据收敛被拒。

use super::*;

fn valid_report_value() -> serde_json::Value {
    let request = RecursionRequest {
        schema: SCHEMA_RECURSION_REQUEST.into(),
        id: "rule.test".into(),
        round: 1,
        prior_report: None,
        axes: vec![AxisState {
            name: "depth".into(),
            declared: vec!["1".into(), "2".into()],
            observed: vec!["1".into()],
            weight: 1.0,
        }],
        targets: vec![TargetState {
            quantity: "spectrum".into(),
            required_status: "recovered".into(),
            observed_status: "recovered".into(),
            models: 1,
        }],
        population: vec![spec("s0", "1", "validated")],
        candidates: vec![spec("s1", "2", "planned")],
        closure: None,
        scope: Default::default(),
        budget: RecursionBudget {
            max_actions: 4,
            max_new_specs: 2,
            max_measurements: 2,
        },
        meta: Map::new(),
    };
    serde_json::to_value(next_round(&request)).unwrap()
}

#[test]
fn kernel_output_passes_the_rule() {
    assert!(check_recursion_round_sound(&valid_report_value()).is_empty());
}

#[test]
fn hand_edited_actions_fail_the_rule() {
    let mut value = valid_report_value();
    let actions = value
        .get_mut("actions")
        .and_then(serde_json::Value::as_array_mut)
        .expect("报告应有动作");
    actions.clear();
    value["budget_used"]["actions"] = json!(0);
    let violations = check_recursion_round_sound(&value);
    assert!(!violations.is_empty());
    assert!(violations
        .iter()
        .any(|violation| violation.message.contains("复算")));
}

#[test]
fn claimed_convergence_without_evidence_fails() {
    let mut value = valid_report_value();
    value["convergence"]["converged"] = json!(true);
    value["gaps"] = json!([]);
    value["convergence"]["open_gaps"] = json!(0);
    let violations = check_recursion_round_sound(&value);
    assert!(!violations.is_empty());
}

#[test]
fn malformed_payload_is_reported_not_panicked() {
    let violations = check_recursion_round_sound(&json!({"schema": "atlas.recursion_report/1"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}

