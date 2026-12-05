//! 命题状态转移的测试：done 攻击改状态，survived 与 undetermined 必须分开。

use super::*;

#[test]
fn a_done_attack_updates_the_proposition_status() {
    let p = proposed_proposition("p1");
    let prior = request_at(1, &["R1"], vec![p.clone()], vec![], None);
    let counterexample = attack_on(&p, 2.0); // |Δ|=1.0 > 0.1 ⇒ refuted
    assert_eq!(counterexample.verdict.as_str(), "refuted");
    let mut transition = build_transition(
        &prior,
        None,
        vec![done(
            "attack_proposition",
            "proposition:p1",
            ActionPayload::Counterexample { counterexample },
        )],
    );
    finalize(&mut transition);
    assert!(
        transition_violations_2(&transition).is_empty(),
        "{:?}",
        transition_violations_2(&transition)
    );
    assert_eq!(transition.next.propositions[0].status, "refuted");
    assert_eq!(transition.next.round, 2);
    // 复算逐字节一致。
    let recomputed = apply_transition_2(
        &transition.prior,
        &transition.actions,
        &transition.receipts,
        &transition.prior_report_digest,
    );
    assert_eq!(canonical(&recomputed), canonical(&transition.next));
}

#[test]
fn survived_attack_marks_supported_and_undetermined_keeps_proposed() {
    let p = proposed_proposition("p1");
    let prior = request_at(1, &["R1"], vec![p.clone()], vec![], None);
    let survived = attack_on(&p, 1.05);
    assert_eq!(survived.verdict.as_str(), "survived");
    let mut transition = build_transition(
        &prior,
        None,
        vec![done(
            "attack_proposition",
            "proposition:p1",
            ActionPayload::Counterexample {
                counterexample: survived,
            },
        )],
    );
    finalize(&mut transition);
    assert!(transition_violations_2(&transition).is_empty());
    assert_eq!(transition.next.propositions[0].status, "supported");

    // undetermined：缺界的测量不产生判定。
    let undecided = attack_proposition(AttackRequest {
        proposition: p.clone(),
        artifact: "a2".into(),
        artifact_digest: "sha256:abc".into(),
        measurement: Measurement {
            quantity: "gap".into(),
            value: 2.0,
            uncertainty: None,
        },
        expected: 1.0,
        object_axes: Default::default(),
        provenance: Provenance {
            session: "s1".into(),
            operation: "proposition.attack".into(),
        },
    })
    .unwrap();
    assert_eq!(undecided.verdict.as_str(), "undetermined");
    let prior2 = request_at(1, &["R1"], vec![p.clone()], vec![], None);
    let mut t2 = build_transition(
        &prior2,
        None,
        vec![done(
            "attack_proposition",
            "proposition:p1",
            ActionPayload::Counterexample {
                counterexample: undecided,
            },
        )],
    );
    finalize(&mut t2);
    assert!(transition_violations_2(&t2).is_empty());
    assert_eq!(t2.next.propositions[0].status, "proposed");
}
