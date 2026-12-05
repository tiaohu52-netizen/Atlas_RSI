//! 参照登记的中立性测试：状态不变，但必须已被接纳。

use super::*;

#[test]
fn register_reference_is_state_neutral_but_must_be_accepted() {
    let p = proposed_proposition("p1");
    let law = referenceable_law("p1");
    let prior = request_at(1, &["R1", "R2"], vec![p.clone()], vec![law.clone()], None);
    let ratification = atlas_proposition::ratify_law(atlas_proposition::RatifyRequest {
        schema: atlas_proposition::SCHEMA_RATIFY_REQUEST.into(),
        law: law.clone(),
        adjudicator: "用户 A".into(),
        reference: "decision/2026-11-14#12".into(),
        code_version: "test-1".into(),
        provenance: Provenance {
            session: "s1".into(),
            operation: "proposition.ratify".into(),
        },
    })
    .unwrap();
    let reference = law_reference(ReferenceRequest {
        ratification: Some(ratification),
        law: law.clone(),
        provenance: Provenance {
            session: "s1".into(),
            operation: "proposition.reference".into(),
        },
    })
    .unwrap();
    let acceptance = accept_reference(AcceptReferenceRequest {
        reference,
        proposition: p.clone(),
        provenance: Provenance {
            session: "s1".into(),
            operation: "proposition.accept_reference".into(),
        },
    })
    .unwrap();
    assert!(acceptance.accepted);
    let mut transition = build_transition(
        &prior,
        None,
        vec![
            done(
                "attack_proposition",
                "proposition:p1",
                ActionPayload::Counterexample {
                    counterexample: attack_on(&p, 1.05),
                },
            ),
            done(
                "register_reference",
                "proposition:p1",
                ActionPayload::Acceptance { acceptance },
            ),
        ],
    );
    finalize(&mut transition);
    assert!(
        transition_violations_2(&transition).is_empty(),
        "{:?}",
        transition_violations_2(&transition)
    );
    // 接纳是证据不是状态变更：命题状态只由 attack 改变。
    assert_eq!(transition.next.propositions[0].status, "supported");
    assert_eq!(transition.next.laws.len(), 1);
}
