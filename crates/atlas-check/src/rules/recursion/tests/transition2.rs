//! 跨层状态转移的正反例：手注入动作与孤儿回执被拒。

use super::*;

// ---------------------------------------------------------------------------
// /2 跨层转移与链（transition_sound_2 / chain_sound_2）
// ---------------------------------------------------------------------------

fn minimal_transition2() -> atlas_recursion::StateTransition2 {
    let report: atlas_recursion::RecursionReport2 =
        serde_json::from_value(minimal_report2()).unwrap();
    let prior = report.request.clone();
    atlas_recursion::StateTransition2 {
        schema: atlas_recursion::SCHEMA_STATE_TRANSITION_2.into(),
        id: prior.id.clone(),
        round: prior.round + 1,
        prior: prior.clone(),
        actions: report.actions.clone(),
        receipts: vec![],
        next: atlas_recursion::apply_transition_2(
            &prior,
            &report.actions,
            &[],
            &report.report_digest,
        ),
        prior_report_digest: report.report_digest.clone(),
        report: Some(report),
    }
}

#[test]
fn cross_layer_transition_replay_passes_the_rule() {
    let value = serde_json::to_value(minimal_transition2()).unwrap();
    let violations = check_recursion_transition_sound_2(&value);
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn hand_injected_action_fails_the_transition_sound_2_rule() {
    let mut transition = minimal_transition2();
    transition.actions.push(atlas_recursion::RecursionAction {
        kind: "cast_spec".into(),
        subject: "spec:smuggled".into(),
        reason: "手注入".into(),
        remedy: "remedy".into(),
        expected_gain: 0.0,
    });
    let value = serde_json::to_value(&transition).unwrap();
    let violations = check_recursion_transition_sound_2(&value);
    assert!(
        violations.iter().any(|v| v.message.contains("不能手注入或篡改")),
        "{violations:?}"
    );
}

#[test]
fn done_receipt_without_payload_fails_the_transition_sound_2_rule() {
    let mut transition = minimal_transition2();
    transition.receipts.push(atlas_recursion::ActionReceipt2 {
        kind: "crystallize_law".into(),
        subject: "law:ghost".into(),
        status: atlas_recursion::RECEIPT_DONE.into(),
        result_ref: "session:s1".into(),
        payload: None,
        reason: None,
    });
    let value = serde_json::to_value(&transition).unwrap();
    let violations = check_recursion_transition_sound_2(&value);
    assert!(
        violations
            .iter()
            .any(|v| v.message.contains("必须携带类型化产物"))
            && violations.iter().any(|v| v.message.contains("孤儿回执")),
        "{violations:?}"
    );
}

#[test]
fn malformed_transition2_is_reported() {
    let violations =
        check_recursion_transition_sound_2(&json!({"schema": "atlas.state_transition/2"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}

