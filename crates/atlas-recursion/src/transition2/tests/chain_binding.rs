//! 两轮链的重算与绑定测试。

use super::*;

#[test]
fn two_round_chain_recomputes_and_binds() {
    let p = proposed_proposition("p1");
    let s1 = request_at(1, &["R1"], vec![p], vec![], None);
    let report1 = crate::next_round_2(None, &s1);
    let mut transition = build_transition(
        &s1,
        None,
        vec![done(
            "attack_proposition",
            "proposition:p1",
            ActionPayload::Counterexample {
                counterexample: attack_on(&proposed_proposition("p1"), 1.05),
            },
        )],
    );
    finalize(&mut transition);
    assert!(transition_violations_2(&transition).is_empty());
    // 第二轮请求 = apply 输出。
    let s2 = transition.next.clone();
    let report2 = crate::next_round_2(Some(&report1.request), &s2);
    let chain = crate::RecursionChain2 {
        schema: crate::SCHEMA_FOUNDRY_CHAIN_2.into(),
        generator: "atlas-recursion tests".into(),
        generator_version: "1".into(),
        counts: crate::ChainCounts {
            rounds: 2,
            converged: (report1.convergence.converged as u64)
                + (report2.convergence.converged as u64),
        },
        chain_linked: true,
        rounds: vec![
            crate::ChainRound2 {
                round: 1,
                request: "r1.json".into(),
                report_ref: "report1.json".into(),
                request_digest: report1.request_digest.clone(),
                report_digest: report1.report_digest.clone(),
                next_state_digest: report1.next_state_digest.clone(),
                gaps: report1.gaps.iter().map(|gap| gap.kind.clone()).collect(),
                actions: report1.actions.len() as u64,
                converged: report1.convergence.converged,
                report: Some(report1.clone()),
            },
            crate::ChainRound2 {
                round: 2,
                request: "r2.json".into(),
                report_ref: "report2.json".into(),
                request_digest: report2.request_digest.clone(),
                report_digest: report2.report_digest.clone(),
                next_state_digest: report2.next_state_digest.clone(),
                gaps: report2.gaps.iter().map(|gap| gap.kind.clone()).collect(),
                actions: report2.actions.len() as u64,
                converged: report2.convergence.converged,
                report: Some(report2),
            },
        ],
    };
    assert!(
        crate::chain_violations_2(&chain).is_empty(),
        "{:?}",
        crate::chain_violations_2(&chain)
    );

    // 篡改链摘要必红。
    let mut broken = chain.clone();
    broken.rounds[1].report_digest = digest("f");
    assert!(crate::chain_violations_2(&broken)
        .iter()
        .any(|message| message.contains("不一致")));
}
