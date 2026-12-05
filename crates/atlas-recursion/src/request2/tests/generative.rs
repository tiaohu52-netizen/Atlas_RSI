//! 生成环（R2）的测试：新可引用规律提出新命题，首轮不生成，已引用不重复。

use super::*;

// ---- R2→R1：T20 生成环（新可判面产生新命题）----
#[test]
fn newly_referenceable_law_proposes_new_propositions() {
    let law = referenceable_law("p1");
    let law_id = law.id.clone();
    let mut prior = request(&["R2"]);
    prior.laws = vec![proposal_law("p1")];
    let mut current = request(&["R2"]);
    current.round = 2;
    current.prior_report = Some(format!("sha256:{}", "0".repeat(64)));
    current.laws = vec![law];
    let report = next_round_2(Some(&prior), &current);
    assert!(!report.convergence.converged);
    assert!(report
        .gaps
        .iter()
        .any(|g| g.kind == "decidable_face_expanded" && g.subject == format!("law:{law_id}")));
    assert!(report
        .actions
        .iter()
        .any(|a| a.kind == "propose_proposition" && a.subject == format!("law:{law_id}")));
    assert!(recursion_violations_2(&report).is_empty());
}

#[test]
fn first_round_referenceable_law_does_not_generate() {
    let mut current = request(&["R2"]);
    current.laws = vec![referenceable_law("p1")];
    let report = next_round_2(None, &current);
    assert!(!report
        .gaps
        .iter()
        .any(|g| g.kind == "decidable_face_expanded"));
    assert!(!report
        .actions
        .iter()
        .any(|a| a.kind == "propose_proposition"));
}

#[test]
fn already_referenceable_law_does_not_regenerate() {
    let mut prior = request(&["R2"]);
    prior.laws = vec![referenceable_law("p1")];
    let mut current = request(&["R2"]);
    current.round = 2;
    current.prior_report = Some(format!("sha256:{}", "0".repeat(64)));
    current.laws = vec![referenceable_law("p1")];
    let report = next_round_2(Some(&prior), &current);
    assert!(!report
        .gaps
        .iter()
        .any(|g| g.kind == "decidable_face_expanded"));
    assert!(report.convergence.converged);
}

#[test]
fn generative_requires_r2_layer() {
    let mut prior = request(&["R1"]);
    prior.laws = vec![proposal_law("p1")];
    let mut current = request(&["R1"]);
    current.round = 2;
    current.prior_report = Some(format!("sha256:{}", "0".repeat(64)));
    current.laws = vec![referenceable_law("p1")];
    let report = next_round_2(Some(&prior), &current);
    assert!(!report
        .gaps
        .iter()
        .any(|g| g.kind == "decidable_face_expanded"));
}

#[test]
fn generative_one_action_per_newly_referenceable_law() {
    let mut prior = request(&["R2"]);
    prior.laws = vec![proposal_law("p1"), proposal_law("p2")];
    let mut current = request(&["R2"]);
    current.round = 2;
    current.prior_report = Some(format!("sha256:{}", "0".repeat(64)));
    current.laws = vec![referenceable_law("p1"), referenceable_law("p2")];
    let report = next_round_2(Some(&prior), &current);
    let count = report
        .actions
        .iter()
        .filter(|a| a.kind == "propose_proposition")
        .count();
    assert_eq!(count, 2);
    assert!(recursion_violations_2(&report).is_empty());
}

#[test]
fn tampered_generative_report_is_flagged() {
    let mut prior = request(&["R2"]);
    prior.laws = vec![proposal_law("p1")];
    let mut current = request(&["R2"]);
    current.round = 2;
    current.prior_report = Some(format!("sha256:{}", "0".repeat(64)));
    current.laws = vec![referenceable_law("p1")];
    let mut report = next_round_2(Some(&prior), &current);
    report.gaps.retain(|g| g.kind != "decidable_face_expanded");
    let violations = recursion_violations_2(&report);
    assert!(
        violations.iter().any(|v| v.contains("复算")),
        "{violations:?}"
    );
}
