//! `atlas.foundry_recursion_chain/1` 的正反例。
//!
//! 每个正例都由轮次核真实生成报告，再按生产者的写法装进链；反例只改一处，
//! 确认规则能定位到「摘要 / 断链 / 谎报连续性」而不是靠整份拒绝。

use std::collections::BTreeMap;

use serde_json::Map;

use crate::{
    chain::{chain_violations, ChainCounts, ChainRound, RecursionChain, SCHEMA_FOUNDRY_CHAIN},
    next_round, AxisState, RecursionBudget, RecursionReport, RecursionRequest, RecursionScope,
    SpecState, TargetState, SCHEMA_RECURSION_REQUEST, SCOPE_EXHAUSTIVE,
};

fn spec(id: &str, status: &str) -> SpecState {
    SpecState {
        spec_id: id.into(),
        spec_digest: format!("sha256:{}", "a".repeat(64)),
        axes: BTreeMap::from([("depth".to_string(), "1".to_string())]),
        status: status.into(),
    }
}

fn request(round: u64, prior: Option<String>) -> RecursionRequest {
    RecursionRequest {
        schema: SCHEMA_RECURSION_REQUEST.into(),
        id: "chain.test".into(),
        round,
        prior_report: prior,
        axes: vec![AxisState {
            name: "depth".into(),
            declared: vec!["1".into()],
            observed: vec!["1".into()],
            weight: 1.0,
        }],
        targets: vec![TargetState {
            quantity: "spectrum".into(),
            required_status: "recovered".into(),
            observed_status: "recovered".into(),
            models: 1,
        }],
        population: vec![spec("s0", "validated")],
        candidates: Vec::new(),
        closure: None,
        scope: RecursionScope {
            kind: SCOPE_EXHAUSTIVE.into(),
        },
        budget: RecursionBudget {
            max_actions: 4,
            max_new_specs: 2,
            max_measurements: 2,
        },
        meta: Map::new(),
    }
}

fn entry(report: &RecursionReport) -> ChainRound {
    ChainRound {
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
    }
}

fn chain_of(reports: &[RecursionReport]) -> RecursionChain {
    RecursionChain {
        schema: SCHEMA_FOUNDRY_CHAIN.into(),
        generator: "foundry_fictional.py".into(),
        generator_version: "2".into(),
        counts: ChainCounts {
            rounds: reports.len() as u64,
            converged: reports
                .iter()
                .filter(|report| report.convergence.converged)
                .count() as u64,
        },
        chain_linked: true,
        rounds: reports.iter().map(entry).collect(),
    }
}

/// 两轮链：第 1 轮不收敛（有候选），第 2 轮收敛（候选铸完）。
fn two_round_chain() -> RecursionChain {
    let mut first = request(1, None);
    first.candidates = vec![spec("s1", "planned")];
    let report1 = next_round(&first);
    let second = request(2, Some(report1.report_digest.clone()));
    let report2 = next_round(&second);
    chain_of(&[report1, report2])
}

#[test]
fn linked_chain_passes() {
    assert_eq!(chain_violations(&two_round_chain()), Vec::<String>::new());
}

#[test]
fn missing_embedded_report_is_rejected() {
    let mut chain = two_round_chain();
    chain.rounds[1].report = None;
    let violations = chain_violations(&chain);
    assert!(
        violations
            .iter()
            .any(|message| message.contains("缺少内嵌报告")),
        "{violations:?}"
    );
}

#[test]
fn tampered_next_state_digest_is_rejected() {
    let mut chain = two_round_chain();
    chain.rounds[0].next_state_digest = format!("sha256:{}", "0".repeat(64));
    let violations = chain_violations(&chain);
    assert!(
        violations
            .iter()
            .any(|message| message.contains("next_state_digest 与链记录")),
        "{violations:?}"
    );
}

#[test]
fn broken_prior_report_is_rejected_and_unlinks_the_chain() {
    let mut chain = two_round_chain();
    let report = chain.rounds[1].report.as_mut().unwrap();
    report.request.prior_report = Some("f".repeat(64));
    let violations = chain_violations(&chain);
    assert!(
        violations
            .iter()
            .any(|message| message.contains("prior_report")),
        "{violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|message| message.contains("chain_linked")),
        "{violations:?}"
    );
}

#[test]
fn lying_about_chain_linked_is_rejected() {
    let mut chain = two_round_chain();
    chain.rounds[1]
        .report
        .as_mut()
        .unwrap()
        .request
        .prior_report = None;
    let violations = chain_violations(&chain);
    assert!(
        violations
            .iter()
            .any(|message| message.contains("chain_linked")),
        "{violations:?}"
    );
}

#[test]
fn counts_must_match_the_rounds() {
    let mut chain = two_round_chain();
    chain.counts.rounds = 3;
    chain.counts.converged = 0;
    let violations = chain_violations(&chain);
    assert!(
        violations
            .iter()
            .any(|message| message.contains("counts.rounds")),
        "{violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|message| message.contains("counts.converged")),
        "{violations:?}"
    );
}

#[test]
fn gap_list_must_match_the_embedded_report() {
    let mut chain = two_round_chain();
    chain.rounds[0].gaps.clear();
    let violations = chain_violations(&chain);
    assert!(
        violations
            .iter()
            .any(|message| message.contains("缺口种类")),
        "{violations:?}"
    );
}

#[test]
fn empty_chain_is_rejected() {
    let mut chain = two_round_chain();
    chain.rounds.clear();
    chain.counts = ChainCounts::default();
    let violations = chain_violations(&chain);
    assert!(
        violations
            .iter()
            .any(|message| message.contains("rounds 为空")),
        "{violations:?}"
    );
}
