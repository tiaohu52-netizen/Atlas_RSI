//! 动作排出与报告复算的测试：攻击/结晶动作、增益计数、字节稳定与词表校验。

use super::*;

#[test]
fn untested_proposition_produces_attack_action() {
    let mut req = request(&["R1"]);
    req.propositions = vec![proposed_proposition("p1")];
    let report = next_round_2(None, &req);
    assert!(!report.convergence.converged);
    assert!(report.gaps.iter().any(|g| g.kind == "proposition_untested"));
    assert!(report
        .actions
        .iter()
        .any(|a| a.kind == "attack_proposition" && a.subject == "proposition:p1"));
}

#[test]
fn decided_proposition_is_quiet() {
    let mut req = request(&["R1"]);
    let mut p = proposed_proposition("p1");
    p.status = "survived".into();
    req.propositions = vec![p];
    let report = next_round_2(None, &req);
    assert!(report.convergence.converged);
}

#[test]
fn unreferenced_law_produces_crystallize_action() {
    let mut req = request(&["R2"]);
    req.laws = vec![proposal_law("p1")];
    let report = next_round_2(None, &req);
    assert!(report.gaps.iter().any(|g| g.kind == "law_unreferenced"));
    assert!(report.actions.iter().any(|a| a.kind == "crystallize_law"));
}

#[test]
fn referenceable_law_is_quiet() {
    let mut req = request(&["R2"]);
    req.laws = vec![referenceable_law("p1")];
    let report = next_round_2(None, &req);
    assert!(report.convergence.converged);
}

#[test]
fn convergence_requires_all_declared_layers() {
    let mut req = request(&["R0", "R1", "R2"]);
    req.propositions = vec![proposed_proposition("p1")];
    req.laws = vec![referenceable_law("p2")];
    // R0  covered, R2 referenceable, but R1 untested ⇒ not converged.
    let report = next_round_2(None, &req);
    assert!(!report.convergence.converged);
    assert!(report.gaps.iter().any(|g| g.kind == "proposition_untested"));
    // T20 闭合：可参照规律 p2 覆盖待判命题 p1 的域 ⇒ 参照接纳动作。
    assert!(report.gaps.iter().any(|g| g.kind == "reference_available"));
    assert!(report
        .actions
        .iter()
        .any(|a| a.kind == "register_reference" && a.subject == "proposition:p1"));
}

#[test]
fn gain_counts_newly_decided_proposition() {
    let mut prior = request(&["R1"]);
    prior.propositions = vec![proposed_proposition("p1")];
    let mut current = request(&["R1"]);
    current.round = 2;
    let mut decided = proposed_proposition("p1");
    decided.status = "survived".into();
    current.propositions = vec![decided];
    let gain = compute_decidability_gain(Some(&prior), &current);
    assert_eq!(gain.newly_decided_propositions, 1);
    assert_eq!(gain.total, 1);
}

#[test]
fn gain_counts_newly_referenceable_law() {
    let mut prior = request(&["R2"]);
    prior.laws = vec![proposal_law("p1")];
    let mut current = request(&["R2"]);
    current.round = 2;
    current.laws = vec![referenceable_law("p1")];
    let gain = compute_decidability_gain(Some(&prior), &current);
    assert_eq!(gain.newly_referenceable_laws, 1);
}

#[test]
fn gain_zero_without_prior() {
    let report = next_round_2(None, &request(&["R0", "R1", "R2"]));
    assert_eq!(report.decidability_gain.total, 0);
}

#[test]
fn report_replay_is_byte_stable() {
    let mut req = request(&["R0", "R1", "R2"]);
    req.propositions = vec![proposed_proposition("p1")];
    req.laws = vec![proposal_law("p2")];
    let report = next_round_2(None, &req);
    let violations = recursion_violations_2(&report);
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn report_with_prior_replay_is_byte_stable() {
    let mut prior = request(&["R1"]);
    prior.propositions = vec![proposed_proposition("p1")];
    let mut current = request(&["R1"]);
    current.round = 2;
    current.prior_report = Some(format!("sha256:{}", "a".repeat(64)));
    let mut decided = proposed_proposition("p1");
    decided.status = "survived".into();
    current.propositions = vec![decided];
    let report = next_round_2(Some(&prior), &current);
    assert_eq!(report.decidability_gain.newly_decided_propositions, 1);
    let violations = recursion_violations_2(&report);
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn tampered_report_is_caught_by_replay() {
    let mut req = request(&["R1"]);
    req.propositions = vec![proposed_proposition("p1")];
    let mut report = next_round_2(None, &req);
    report.gaps.clear();
    let violations = recursion_violations_2(&report);
    assert!(
        violations.iter().any(|v| v.contains("复算")),
        "{violations:?}"
    );
}

#[test]
fn unknown_layer_is_flagged() {
    let mut req = request(&["R0"]);
    req.layers = vec!["R9".into()];
    let report = next_round_2(None, &req);
    let violations = recursion_violations_2(&report);
    assert!(
        violations.iter().any(|v| v.contains("R9")),
        "{violations:?}"
    );
}

#[test]
fn gain_total_mismatch_is_flagged() {
    let mut req = request(&["R1"]);
    req.propositions = vec![proposed_proposition("p1")];
    let mut report = next_round_2(None, &req);
    report.decidability_gain.total = 99;
    let violations = recursion_violations_2(&report);
    assert!(
        violations
            .iter()
            .any(|v| v.contains("decidability_gain.total")),
        "{violations:?}"
    );
}
