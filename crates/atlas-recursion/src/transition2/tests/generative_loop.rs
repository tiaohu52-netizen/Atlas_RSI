//! 生成环跨轮转移的测试：多轮提出新命题并逐轮绑定状态。

use super::*;

#[test]
fn the_generative_loop_emits_new_propositions_across_rounds() {
    // 第 1 轮：命题待攻击 + 规律未可参照。
    let p1 = proposed_proposition("p1");
    let s1 = request_at(
        1,
        &["R1", "R2"],
        vec![p1.clone()],
        vec![proposal_law("p1")],
        None,
    );
    let report1 = crate::next_round_2(None, &s1);
    let mut updated = proposal_law("p1");
    updated.authority = AUTHORITY_USER_RATIFIED.into();
    updated.transfer = Some(Transfer {
        schema: SCHEMA_TRANSFER.into(),
        anchor: "anchor".into(),
        deviation: 0.2,
        uncertainty: Some(0.05),
    });
    // 第 1→2 轮：attack(survived) + crystallize(补迁移批准 ⇒ 同 id 更新为可参照)。
    let mut t1 = build_transition(
        &s1,
        None,
        vec![
            done(
                "attack_proposition",
                "proposition:p1",
                ActionPayload::Counterexample {
                    counterexample: attack_on(&p1, 1.05),
                },
            ),
            done(
                "crystallize_law",
                "law:law.p1",
                ActionPayload::Law { law: updated },
            ),
        ],
    );
    finalize(&mut t1);
    assert!(
        transition_violations_2(&t1).is_empty(),
        "{:?}",
        transition_violations_2(&t1)
    );
    let s2 = t1.next.clone();
    // 第 2 轮报告：规律新变为可参照 ⇒ 生成环排出 propose_proposition。
    let report2 = crate::next_round_2(Some(&report1.request), &s2);
    assert!(report2
        .actions
        .iter()
        .any(|action| action.kind == "propose_proposition"));
    // 第 2→3 轮：新命题进池。
    let new_p = proposed_proposition("p2");
    let mut t2 = build_transition(
        &s2,
        Some(&report1.request),
        vec![done(
            "propose_proposition",
            "law:law.p1",
            ActionPayload::Proposition { proposition: new_p },
        )],
    );
    finalize(&mut t2);
    assert!(
        transition_violations_2(&t2).is_empty(),
        "{:?}",
        transition_violations_2(&t2)
    );
    let ids: Vec<&str> = t2.next.propositions.iter().map(|p| p.id.as_str()).collect();
    assert_eq!(ids, vec!["p1", "p2"]);
}
