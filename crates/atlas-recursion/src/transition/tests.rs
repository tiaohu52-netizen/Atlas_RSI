use super::*;
use crate::{
    AxisState, RecursionBudget, RecursionScope, SpecState, TargetState, SCOPE_AXIS_COVERAGE,
};
use serde_json::Map;
use std::collections::BTreeMap;

fn spec(id: &str, depth: &str, status: &str) -> SpecState {
    let mut axes = BTreeMap::new();
    axes.insert("depth".to_string(), depth.to_string());
    SpecState {
        spec_id: id.into(),
        spec_digest: format!("sha256:{}", "0".repeat(64)),
        axes,
        status: status.into(),
    }
}

fn prior() -> RecursionRequest {
    RecursionRequest {
        schema: SCHEMA_RECURSION_REQUEST.into(),
        id: "chain".into(),
        round: 1,
        prior_report: None,
        axes: vec![AxisState {
            name: "depth".into(),
            declared: vec!["1".into(), "2".into()],
            observed: vec!["1".into()],
            weight: 1.0,
        }],
        targets: vec![TargetState {
            quantity: "metric".into(),
            required_status: "recovered".into(),
            observed_status: "recovered".into(),
            models: 2,
        }],
        population: vec![spec("s0", "1", "validated")],
        candidates: vec![spec("s1", "2", "planned")],
        closure: None,
        scope: RecursionScope {
            kind: SCOPE_AXIS_COVERAGE.into(),
        },
        budget: RecursionBudget {
            max_actions: 16,
            max_new_specs: 8,
            max_measurements: 4,
        },
        meta: Map::new(),
    }
}

fn digest() -> String {
    format!("sha256:{}", "a".repeat(64))
}

fn done_receipt(action: &RecursionAction, p: &RecursionRequest) -> ActionReceipt {
    let spec_id = action.subject.strip_prefix("spec:").unwrap();
    let mut result = p
        .candidates
        .iter()
        .find(|c| c.spec_id == spec_id)
        .unwrap()
        .clone();
    result.status = "cast".into();
    ActionReceipt {
        kind: action.kind.clone(),
        subject: action.subject.clone(),
        status: RECEIPT_DONE.into(),
        result_ref: "artifact:sha256:abc".into(),
        spec: Some(result),
        target: None,
        closure: None,
        reason: None,
    }
}

fn valid_transition() -> StateTransition {
    let p = prior();
    let actions = crate::round::next_round(&p).actions;
    let receipts: Vec<ActionReceipt> = actions.iter().map(|a| done_receipt(a, &p)).collect();
    let next = apply_transition(&p, &actions, &receipts, &digest());
    StateTransition {
        schema: SCHEMA_STATE_TRANSITION.into(),
        id: p.id.clone(),
        round: 2,
        prior: p,
        actions,
        receipts,
        next,
        prior_report_digest: digest(),
    }
}

#[test]
fn valid_transition_passes() {
    let t = valid_transition();
    assert!(
        transition_violations(&t).is_empty(),
        "{:?}",
        transition_violations(&t)
    );
    // cast 把候选搬进种群，observed 由投影重算到 [1,2]。
    assert!(t.next.candidates.is_empty());
    assert_eq!(t.next.population.len(), 2);
    assert_eq!(
        t.next.axes[0].observed,
        vec!["1".to_string(), "2".to_string()]
    );
    assert_eq!(t.next.round, 2);
}

#[test]
fn tampered_next_population_is_rejected() {
    let mut t = valid_transition();
    // 夹带一个动作未产生的种群规格：跨轮绑定必须抓住。
    t.next.population.push(spec("smuggled", "2", "validated"));
    let violations = transition_violations(&t);
    assert!(
        violations.iter().any(|v| v.contains("跨轮状态绑定")),
        "{violations:?}"
    );
}

#[test]
fn hand_injected_action_is_rejected() {
    let mut t = valid_transition();
    t.actions.push(RecursionAction {
        kind: "cast_spec".into(),
        subject: "spec:forged".into(),
        reason: "手注入".into(),
        remedy: "x".into(),
        expected_gain: 0.0,
    });
    let violations = transition_violations(&t);
    assert!(
        violations
            .iter()
            .any(|v| v.contains("next_round(prior).actions")),
        "{violations:?}"
    );
}

#[test]
fn missing_receipt_is_rejected() {
    let mut t = valid_transition();
    t.receipts.clear();
    let violations = transition_violations(&t);
    assert!(
        violations.iter().any(|v| v.contains("没有回执")),
        "{violations:?}"
    );
}

#[test]
fn failed_receipt_without_reason_is_rejected() {
    let mut t = valid_transition();
    t.receipts[0].status = RECEIPT_FAILED.into();
    t.receipts[0].reason = None;
    let violations = transition_violations(&t);
    assert!(
        violations.iter().any(|v| v.contains("必须带 reason")),
        "{violations:?}"
    );
}

#[test]
fn failed_receipt_keeps_state_unchanged() {
    let p = prior();
    let actions = crate::round::next_round(&p).actions;
    let mut receipts: Vec<ActionReceipt> = actions.iter().map(|a| done_receipt(a, &p)).collect();
    receipts[0].status = RECEIPT_FAILED.into();
    receipts[0].reason = Some("生成器拒绝".into());
    receipts[0].spec = None;
    let next = apply_transition(&p, &actions, &receipts, &digest());
    let t = StateTransition {
        schema: SCHEMA_STATE_TRANSITION.into(),
        id: p.id.clone(),
        round: 2,
        prior: p,
        actions,
        receipts,
        next,
        prior_report_digest: digest(),
    };
    assert!(
        transition_violations(&t).is_empty(),
        "{:?}",
        transition_violations(&t)
    );
    // 失败回执不铸造：候选仍在，种群不变。
    assert_eq!(t.next.candidates.len(), 1);
    assert_eq!(t.next.population.len(), 1);
}

#[test]
fn wrong_prior_report_is_rejected() {
    let mut t = valid_transition();
    t.next.prior_report = Some(format!("sha256:{}", "b".repeat(64)));
    let violations = transition_violations(&t);
    assert!(
        violations.iter().any(|v| v.contains("链向前绑定")),
        "{violations:?}"
    );
}

#[test]
fn round_mismatch_is_rejected() {
    let mut t = valid_transition();
    t.round = 3;
    let violations = transition_violations(&t);
    assert!(
        violations.iter().any(|v| v.contains("prior.round+1")),
        "{violations:?}"
    );
}
