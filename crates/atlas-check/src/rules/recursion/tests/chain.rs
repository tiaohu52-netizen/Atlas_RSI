//! 递归链的正反例：内核链通过、缺内嵌报告与断链被拒。

use super::*;

fn chain_value() -> Value {
    let first = next_round(&round_request(1, None));
    let second = next_round(&round_request(2, Some(first.report_digest.clone())));
    let entry = |report: &RecursionReport| ChainRound {
        round: report.round,
        request: format!("round_{}.request.json", report.round),
        report_ref: format!("round_{}.report.json", report.round),
        request_digest: report.request_digest.clone(),
        report_digest: report.report_digest.clone(),
        next_state_digest: report.next_state_digest.clone(),
        gaps: report.gaps.iter().map(|gap| gap.kind.clone()).collect(),
        actions: report.actions.len() as u64,
        converged: report.convergence.converged,
        report: Some(report.clone()),
    };
    let chain = RecursionChain {
        schema: SCHEMA_FOUNDRY_CHAIN.into(),
        generator: "foundry_fictional.py".into(),
        generator_version: "2".into(),
        counts: ChainCounts {
            rounds: 2,
            converged: 2,
        },
        chain_linked: true,
        rounds: vec![entry(&first), entry(&second)],
    };
    serde_json::to_value(chain).unwrap()
}

#[test]
fn kernel_chain_passes_the_rule() {
    let violations = check_recursion_chain_sound(&chain_value());
    assert_eq!(violations.len(), 0, "{violations:?}");
}

#[test]
fn chain_without_embedded_report_fails() {
    let mut value = chain_value();
    value["rounds"][1]["report"] = Value::Null;
    let violations = check_recursion_chain_sound(&value);
    assert!(!violations.is_empty());
    assert!(violations
        .iter()
        .any(|violation| violation.message.contains("缺少内嵌报告")));
}

#[test]
fn broken_chain_link_fails() {
    let mut value = chain_value();
    value["rounds"][1]["report"]["request"]["prior_report"] = json!("f".repeat(64));
    let violations = check_recursion_chain_sound(&value);
    assert!(!violations.is_empty());
    assert!(violations.iter().any(|violation| {
        violation.message.contains("prior_report") && violation.message.contains("不一致")
    }));
}

#[test]
fn malformed_chain_is_reported_not_panicked() {
    let violations = check_recursion_chain_sound(&json!({"schema": "atlas.foundry_recursion_chain/1"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}

