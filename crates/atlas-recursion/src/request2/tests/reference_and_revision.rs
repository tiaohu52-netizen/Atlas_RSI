//! 参照登记与规律撤回的测试：登记去重、撤回蕴含与覆盖判据。

use super::*;

#[test]
fn referenceable_law_covering_proposition_emits_register_reference() {
    let mut req = request(&["R2"]);
    req.propositions = vec![proposed_proposition("p1")];
    req.laws = vec![referenceable_law("p2")];
    let report = next_round_2(None, &req);
    assert!(report
        .gaps
        .iter()
        .any(|g| g.kind == "reference_available" && g.subject == "proposition:p1"));
    assert!(report
        .actions
        .iter()
        .any(|a| a.kind == "register_reference" && a.subject == "proposition:p1"));
    assert!(recursion_violations_2(&report).is_empty());
}

#[test]
fn non_covering_law_does_not_emit_register_reference() {
    let mut req = request(&["R2"]);
    req.propositions = vec![proposed_proposition("p1")];
    // 规律域受限（norm_kind=rmsnorm），命题域不限定 ⇒ 规律域不覆盖命题域，不外推。
    let restricted = Domain {
        family: "toy".into(),
        axes: BTreeMap::from([("norm_kind".to_string(), vec!["rmsnorm".to_string()])]),
    };
    req.laws = vec![law_with_domain("p2", restricted)];
    let report = next_round_2(None, &req);
    assert!(!report
        .actions
        .iter()
        .any(|a| a.kind == "register_reference"));
    assert!(!report.gaps.iter().any(|g| g.kind == "reference_available"));
}

#[test]
fn register_reference_is_deduped_per_proposition() {
    let mut req = request(&["R2"]);
    req.propositions = vec![proposed_proposition("p1")];
    req.laws = vec![referenceable_law("p2"), referenceable_law("p3")];
    let report = next_round_2(None, &req);
    let count = report
        .actions
        .iter()
        .filter(|a| a.kind == "register_reference" && a.subject == "proposition:p1")
        .count();
    assert_eq!(count, 1);
    assert!(recursion_violations_2(&report).is_empty());
}

#[test]
fn decided_proposition_is_not_targeted_by_reference() {
    let mut req = request(&["R2"]);
    let mut p = proposed_proposition("p1");
    p.status = "survived".into();
    req.propositions = vec![p];
    req.laws = vec![referenceable_law("p2")];
    let report = next_round_2(None, &req);
    assert!(!report
        .actions
        .iter()
        .any(|a| a.kind == "register_reference"));
}

#[test]
fn refuted_proposition_implicating_law_emits_revise_law() {
    let mut req = request(&["R1"]);
    req.propositions = vec![refuted_proposition("p1")];
    req.laws = vec![proposal_law("p1")];
    let report = next_round_2(None, &req);
    assert!(report
        .gaps
        .iter()
        .any(|g| g.kind == "law_refuted" && g.subject == "proposition:p1"));
    assert!(report
        .actions
        .iter()
        .any(|a| a.kind == "revise_law" && a.subject == "proposition:p1"));
    assert!(!report.convergence.converged);
    assert!(recursion_violations_2(&report).is_empty());
}

#[test]
fn refuted_proposition_without_implicated_law_is_quiet() {
    let mut req = request(&["R1"]);
    req.propositions = vec![refuted_proposition("p1")];
    req.laws = vec![];
    let report = next_round_2(None, &req);
    assert!(!report.actions.iter().any(|a| a.kind == "revise_law"));
    assert!(!report.gaps.iter().any(|g| g.kind == "law_refuted"));
    assert!(report.convergence.converged);
}

#[test]
fn non_covering_law_is_not_implicated_by_refutation() {
    let mut req = request(&["R1"]);
    req.propositions = vec![refuted_proposition("p1")];
    // 规律域受限（norm_kind=rmsnorm），命题域不限定 ⇒ 规律域不覆盖命题域，不牵连。
    let restricted = Domain {
        family: "toy".into(),
        axes: BTreeMap::from([("norm_kind".to_string(), vec!["rmsnorm".to_string()])]),
    };
    req.laws = vec![law_with_domain("p2", restricted)];
    let report = next_round_2(None, &req);
    assert!(!report.actions.iter().any(|a| a.kind == "revise_law"));
}

#[test]
fn survived_proposition_does_not_emit_revise_law() {
    let mut req = request(&["R1"]);
    let mut p = proposed_proposition("p1");
    p.status = "survived".into();
    req.propositions = vec![p];
    req.laws = vec![proposal_law("p1")];
    let report = next_round_2(None, &req);
    assert!(!report.actions.iter().any(|a| a.kind == "revise_law"));
}

#[test]
fn revise_law_is_deduped_per_proposition() {
    let mut req = request(&["R1"]);
    req.propositions = vec![refuted_proposition("p1")];
    req.laws = vec![proposal_law("p1"), proposal_law("p2")];
    let report = next_round_2(None, &req);
    let count = report
        .actions
        .iter()
        .filter(|a| a.kind == "revise_law" && a.subject == "proposition:p1")
        .count();
    assert_eq!(count, 1);
    assert!(recursion_violations_2(&report).is_empty());
}
