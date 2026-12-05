//! 规律台账转移的测试：结晶回执写入台账，同 id 不同公式被拒。

use super::*;

#[test]
fn crystallize_receipt_updates_the_law_ledger() {
    let law = proposal_law("p1");
    let prior = request_at(1, &["R2"], vec![], vec![law.clone()], None);
    // 核对 law_unreferenced 缺口排 crystallize_law。
    let mut updated = law.clone();
    updated.authority = AUTHORITY_USER_RATIFIED.into();
    let mut transition = build_transition(
        &prior,
        None,
        vec![done(
            "crystallize_law",
            "law:law.p1",
            ActionPayload::Law { law: updated },
        )],
    );
    finalize(&mut transition);
    assert!(
        transition_violations_2(&transition).is_empty(),
        "{:?}",
        transition_violations_2(&transition)
    );
    assert_eq!(transition.next.laws.len(), 1);
    assert_eq!(transition.next.laws[0].authority, "user_ratified");
}

#[test]
fn crystallize_rejects_same_id_with_a_different_formula() {
    let law = proposal_law("p1");
    let prior = request_at(1, &["R2"], vec![], vec![law.clone()], None);
    let mut drifted = law.clone();
    drifted.formula = "gap = g(x)".into();
    let mut transition = build_transition(
        &prior,
        None,
        vec![done(
            "crystallize_law",
            "law:law.p1",
            ActionPayload::Law { law: drifted },
        )],
    );
    finalize(&mut transition);
    assert!(transition_violations_2(&transition)
        .iter()
        .any(|message| message.contains("同 ID 不同公式")));
}
