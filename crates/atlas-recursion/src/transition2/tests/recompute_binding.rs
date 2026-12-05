//! 状态重算绑定与越界攻击的测试：next 篡改被拒，攻击不存在的命题被拒。

use super::*;

#[test]
fn tampered_next_state_is_rejected_by_recompute() {
    let p = proposed_proposition("p1");
    let prior = request_at(1, &["R1"], vec![p], vec![], None);
    let mut transition = build_transition(
        &prior,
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
    // 夹带一条未声明的命题进 next。
    transition
        .next
        .propositions
        .push(proposed_proposition("smuggled"));
    assert!(transition_violations_2(&transition)
        .iter()
        .any(|message| message.contains("不能夹带篡改")));
}

#[test]
fn attack_targeting_a_missing_proposition_is_refused() {
    let p = proposed_proposition("p1");
    let prior = request_at(1, &["R1"], vec![p], vec![], None);
    // 主体说攻 p2（不在命题池），产物也是 p2：主体自洽但对象不存在。
    let mut transition = build_transition(
        &prior,
        None,
        vec![done(
            "attack_proposition",
            "proposition:p2",
            ActionPayload::Counterexample {
                counterexample: attack_on(&proposed_proposition("p2"), 1.05),
            },
        )],
    );
    finalize(&mut transition);
    let violations = transition_violations_2(&transition);
    assert!(violations
        .iter()
        .any(|message| message.contains("不在 prior 命题池里")));
    // 孤儿回执（核没有为 p2 排动作）也同时被点名。
    assert!(violations
        .iter()
        .any(|message| message.contains("孤儿回执")));
}
