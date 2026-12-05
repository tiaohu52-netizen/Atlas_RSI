//! 跨层递归链的正反例：摘要被改即被拒。

use super::*;

fn minimal_chain2() -> atlas_recursion::RecursionChain2 {
    let report: atlas_recursion::RecursionReport2 =
        serde_json::from_value(minimal_report2()).unwrap();
    atlas_recursion::RecursionChain2 {
        schema: atlas_recursion::SCHEMA_FOUNDRY_CHAIN_2.into(),
        generator: "atlas-check tests".into(),
        generator_version: "1".into(),
        counts: atlas_recursion::ChainCounts {
            rounds: 1,
            converged: report.convergence.converged as u64,
        },
        chain_linked: true,
        rounds: vec![atlas_recursion::ChainRound2 {
            round: 1,
            request: "r1.json".into(),
            report_ref: "report1.json".into(),
            request_digest: report.request_digest.clone(),
            report_digest: report.report_digest.clone(),
            next_state_digest: report.next_state_digest.clone(),
            gaps: report.gaps.iter().map(|gap| gap.kind.clone()).collect(),
            actions: report.actions.len() as u64,
            converged: report.convergence.converged,
            report: Some(report),
        }],
    }
}

#[test]
fn cross_layer_chain_replay_passes_the_rule() {
    let value = serde_json::to_value(minimal_chain2()).unwrap();
    let violations = check_recursion_chain_sound_2(&value);
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn tampered_chain_digest_fails_the_chain_sound_2_rule() {
    let mut chain = minimal_chain2();
    chain.rounds[0].report_digest = format!("sha256:{}", "f".repeat(64));
    let value = serde_json::to_value(&chain).unwrap();
    let violations = check_recursion_chain_sound_2(&value);
    assert!(
        violations.iter().any(|v| v.message.contains("不一致")),
        "{violations:?}"
    );
}

#[test]
fn malformed_chain2_is_reported() {
    let violations =
        check_recursion_chain_sound_2(&json!({"schema": "atlas.foundry_recursion_chain/2"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}
