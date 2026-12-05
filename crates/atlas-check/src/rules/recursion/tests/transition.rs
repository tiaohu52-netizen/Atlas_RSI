//! 状态转移的正反例：合法转移通过、跨轮偷渡人口被拒。

use super::*;

// ---- recursion.transition_sound ----

use atlas_recursion::{
    apply_transition, ActionReceipt, StateTransition, RECEIPT_DONE, SCHEMA_STATE_TRANSITION,
};

fn transition_prior() -> RecursionRequest {
    let mut req = round_request(1, None);
    req.axes = vec![AxisState {
        name: "depth".into(),
        declared: vec!["1".into(), "2".into()],
        observed: vec!["1".into()],
        weight: 1.0,
    }];
    req.candidates = vec![spec("s1", "2", "planned")];
    req
}

fn transition_value() -> Value {
    let prior = transition_prior();
    let actions = next_round(&prior).actions;
    let receipts: Vec<ActionReceipt> = actions
        .iter()
        .map(|a| {
            let id = a.subject.strip_prefix("spec:").unwrap();
            let mut s = prior.candidates.iter().find(|c| c.spec_id == id).unwrap().clone();
            s.status = "cast".into();
            ActionReceipt {
                kind: a.kind.clone(),
                subject: a.subject.clone(),
                status: RECEIPT_DONE.into(),
                result_ref: "artifact:sha256:abc".into(),
                spec: Some(s),
                target: None,
                closure: None,
                reason: None,
            }
        })
        .collect();
    let digest = format!("sha256:{}", "c".repeat(64));
    let next = apply_transition(&prior, &actions, &receipts, &digest);
    let t = StateTransition {
        schema: SCHEMA_STATE_TRANSITION.into(),
        id: prior.id.clone(),
        round: 2,
        prior,
        actions,
        receipts,
        next,
        prior_report_digest: digest,
    };
    serde_json::to_value(t).unwrap()
}

#[test]
fn valid_transition_passes_the_rule() {
    let violations = check_recursion_transition_sound(&transition_value());
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn smuggled_population_fails_the_rule() {
    let mut value = transition_value();
    value["next"]["population"].as_array_mut().unwrap().push(json!({
        "spec_id": "smuggled",
        "spec_digest": format!("sha256:{}", "d".repeat(64)),
        "axes": {"depth": "2"},
        "status": "validated"
    }));
    let violations = check_recursion_transition_sound(&value);
    assert!(violations.iter().any(|v| v.message.contains("跨轮状态绑定")), "{violations:?}");
}

#[test]
fn malformed_transition_is_reported_not_panicked() {
    let violations =
        check_recursion_transition_sound(&json!({"schema": "atlas.state_transition/1"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}

