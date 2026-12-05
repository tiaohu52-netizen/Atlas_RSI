//! 复发（T3/T4）的测试：复发缺口触发内核改进，首轮无复发，缺层安静。

use super::*;

#[test]
fn recurring_gap_kind_produces_improve_kernel() {
    let (prior, current) = t34_pair();
    let report = next_round_2(Some(&prior), &current);
    assert!(report
        .gaps
        .iter()
        .any(|g| g.kind == "kernel_improvement_recurring"
            && g.subject == "gap_kind:proposition_untested"));
    assert!(report
        .actions
        .iter()
        .any(|a| a.kind == "improve_kernel" && a.subject == "gap_kind:proposition_untested"));
    assert!(recursion_violations_2(&report).is_empty());
}

#[test]
fn first_round_has_no_recurrence() {
    let mut current = request(&["R1", "R4"]);
    current.propositions = vec![proposed_proposition("p1")];
    let report = next_round_2(None, &current);
    assert!(report.gaps.iter().any(|g| g.kind == "proposition_untested"));
    assert!(!report
        .gaps
        .iter()
        .any(|g| g.kind == "kernel_improvement_recurring"));
    assert!(!report.actions.iter().any(|a| a.kind == "improve_kernel"));
}

#[test]
fn resolved_gap_does_not_recur() {
    let (prior, mut current) = t34_pair();
    current.propositions[0].status = "survived".into();
    let report = next_round_2(Some(&prior), &current);
    assert!(!report
        .gaps
        .iter()
        .any(|g| g.kind == "kernel_improvement_recurring"));
    assert!(!report.actions.iter().any(|a| a.kind == "improve_kernel"));
    assert!(report.convergence.converged);
}

#[test]
fn newly_appearing_gap_does_not_recur() {
    let mut prior = request(&["R1", "R4"]);
    prior.propositions = vec![];
    let mut current = request(&["R1", "R4"]);
    current.round = 2;
    current.prior_report = Some(format!("sha256:{}", "0".repeat(64)));
    current.propositions = vec![proposed_proposition("p1")];
    let report = next_round_2(Some(&prior), &current);
    assert!(report.gaps.iter().any(|g| g.kind == "proposition_untested"));
    assert!(!report
        .gaps
        .iter()
        .any(|g| g.kind == "kernel_improvement_recurring"));
}

#[test]
fn recurrence_without_r4_layer_is_quiet() {
    let (prior, mut current) = t34_pair();
    current.layers = vec!["R1".into()];
    let report = next_round_2(Some(&prior), &current);
    assert!(!report
        .gaps
        .iter()
        .any(|g| g.kind == "kernel_improvement_recurring"));
    assert!(!report.actions.iter().any(|a| a.kind == "improve_kernel"));
}

#[test]
fn one_improve_kernel_per_recurring_kind() {
    let mut prior = request(&["R1", "R2", "R4"]);
    prior.propositions = vec![proposed_proposition("p1"), proposed_proposition("p2")];
    prior.laws = vec![proposal_law("L1")];
    let mut current = request(&["R1", "R2", "R4"]);
    current.round = 2;
    current.prior_report = Some(format!("sha256:{}", "0".repeat(64)));
    current.propositions = vec![proposed_proposition("p1"), proposed_proposition("p2")];
    current.laws = vec![proposal_law("L1")];
    let report = next_round_2(Some(&prior), &current);
    let improve: Vec<_> = report
        .actions
        .iter()
        .filter(|a| a.kind == "improve_kernel")
        .collect();
    assert_eq!(improve.len(), 2);
    assert!(improve
        .iter()
        .any(|a| a.subject == "gap_kind:proposition_untested"));
    assert!(improve
        .iter()
        .any(|a| a.subject == "gap_kind:law_unreferenced"));
    assert!(recursion_violations_2(&report).is_empty());
}

#[test]
fn t34_gap_is_excluded_from_prior_recompute() {
    // T34 用 next_round_2(None, prior) 复算 prior 结构性缺口；None prior ⇒ T34 安静，
    // 故 kernel_improvement_recurring 永不进入 prior_kinds，不会自我触发。
    let mut req = request(&["R1", "R4"]);
    req.propositions = vec![proposed_proposition("p1")];
    let recomputed = next_round_2(None, &req);
    assert!(recomputed
        .gaps
        .iter()
        .any(|g| g.kind == "proposition_untested"));
    assert!(!recomputed
        .gaps
        .iter()
        .any(|g| g.kind == "kernel_improvement_recurring"));
}

#[test]
fn tampered_t34_report_is_flagged() {
    let (prior, current) = t34_pair();
    let mut report = next_round_2(Some(&prior), &current);
    report
        .gaps
        .retain(|g| g.kind != "kernel_improvement_recurring");
    let violations = recursion_violations_2(&report);
    assert!(
        violations.iter().any(|v| v.contains("复算")),
        "{violations:?}"
    );
}
