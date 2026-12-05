//! 规律撤回的测试：撤回蕴含的规律，对另一台账计算的撤回被拒。

use super::*;

#[test]
fn revise_law_retracts_implicated_laws_from_the_ledger() {
    let p = refuted_proposition("p1");
    let law = proposal_law("p1");
    let prior = request_at(1, &["R1", "R2"], vec![p.clone()], vec![law.clone()], None);
    let revision = propose_revision(ProposeRevisionRequest {
        counterexample: attack_on(&p, 2.0),
        proposition: p,
        laws: prior.laws.clone(),
        budget: atlas_proposition::BudgetDecl {
            max_worlds: 8,
            max_subsets: 256,
        },
        provenance: Provenance {
            session: "s1".into(),
            operation: "proposition.propose_revision".into(),
        },
    })
    .unwrap();
    assert_eq!(revision.retracted, vec!["law.p1"]);
    let mut transition = build_transition(
        &prior,
        None,
        vec![
            done(
                "revise_law",
                "proposition:p1",
                ActionPayload::Revision { revision },
            ),
            skipped(
                "crystallize_law",
                "law:law.p1",
                "用户冻结台账，本轮不重结晶",
            ),
        ],
    );
    finalize(&mut transition);
    assert!(
        transition_violations_2(&transition).is_empty(),
        "{:?}",
        transition_violations_2(&transition)
    );
    assert!(transition.next.laws.is_empty(), "被撤回规律必须离开台账");
}

#[test]
fn revise_law_rejects_a_revision_computed_against_another_ledger() {
    let p = refuted_proposition("p1");
    let law = proposal_law("p1");
    let prior = request_at(1, &["R1", "R2"], vec![p.clone()], vec![law.clone()], None);
    let other_ledger = vec![proposal_law("pX")];
    let revision = propose_revision(ProposeRevisionRequest {
        counterexample: attack_on(&p, 2.0),
        proposition: p,
        laws: other_ledger,
        budget: atlas_proposition::BudgetDecl {
            max_worlds: 8,
            max_subsets: 256,
        },
        provenance: Provenance {
            session: "s1".into(),
            operation: "proposition.propose_revision".into(),
        },
    })
    .unwrap();
    let mut transition = build_transition(
        &prior,
        None,
        vec![
            done(
                "revise_law",
                "proposition:p1",
                ActionPayload::Revision { revision },
            ),
            skipped("crystallize_law", "law:law.p1", "本轮不重结晶"),
        ],
    );
    finalize(&mut transition);
    assert!(transition_violations_2(&transition)
        .iter()
        .any(|message| message.contains("与 prior 台账不一致")));
}
