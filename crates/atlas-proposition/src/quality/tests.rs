use super::*;
use crate::contract::{
    Domain, Transfer, AUTHORITY_PROPOSAL, SCHEMA_LAW, SCHEMA_TRANSFER, STATUS_DOMAIN_RESTRICTED,
    STATUS_SUPPORTED,
};

fn law(id: &str, support: usize, refuted: usize) -> Law {
    let status = if refuted == 0 { STATUS_SUPPORTED } else { STATUS_DOMAIN_RESTRICTED };
    Law {
        schema: SCHEMA_LAW.into(),
        id: id.into(),
        formula: "gap = f(x)".into(),
        domain: Domain { family: "toy".into(), axes: BTreeMap::new() },
        support: (0..support).map(|i| format!("p@anchor{i}")).collect(),
        support_records: Vec::new(),
        counterexamples: (0..refuted).map(|i| format!("p@ref{i}")).collect(),
        transfer: None,
        status: status.into(),
        authority: AUTHORITY_PROPOSAL.into(),
    }
}

fn with_transfer(mut l: Law, deviation: f64) -> Law {
    l.transfer = Some(Transfer {
        schema: SCHEMA_TRANSFER.into(),
        anchor: "anchor".into(),
        deviation,
        uncertainty: Some(0.05),
    });
    l
}

fn axis(id: &str, direction: &str, quantum: f64) -> AxisDecl {
    AxisDecl { id: id.into(), direction: direction.into(), quantum, unit: None }
}

fn request(laws: Vec<Law>, axes: Vec<AxisDecl>) -> OrderLawsRequest {
    OrderLawsRequest {
        laws,
        axes,
        domain_widths: BTreeMap::new(),
        view: VIEW_STRUCTURE.into(),
        max_slices: Some(1024),
        check_budget: Some(1024),
        provenance: Provenance { session: "s".into(), operation: "proposition.order_laws".into() },
    }
}

#[test]
fn more_support_dominates() {
    let req = request(
        vec![law("law.a", 2, 0), law("law.b", 1, 0)],
        vec![axis(AXIS_SUPPORT_COUNT, "max", 1.0)],
    );
    let q = order_laws(req).expect("produces order");
    assert_eq!(q.report.front, vec!["law.a"]);
    assert_eq!(q.report.pairwise[0].relation, "dominates");
    assert!(law_quality_order_violations(&q).is_empty());
}

#[test]
fn declared_axis_order_is_preserved_in_pair_reports() {
    // 先声明反例轴、后声明支撑轴：序报告必须按声明顺序给出共享轴，不能自行重排。
    let req = request(
        vec![law("law.a", 2, 0), law("law.b", 1, 0)],
        vec![
            axis(AXIS_COUNTEREXAMPLE_COUNT, "min", 1.0),
            axis(AXIS_SUPPORT_COUNT, "max", 1.0),
        ],
    );
    let q = order_laws(req).expect("produces order");
    assert_eq!(
        q.axes.iter().map(|axis| axis.id.as_str()).collect::<Vec<_>>(),
        vec![AXIS_COUNTEREXAMPLE_COUNT, AXIS_SUPPORT_COUNT]
    );
    assert_eq!(
        q.report.pairwise[0].shared_axes,
        vec![AXIS_COUNTEREXAMPLE_COUNT, AXIS_SUPPORT_COUNT]
    );
}

#[test]
fn real_tradeoff_keeps_both_on_front_no_ranking() {
    // law.a 支撑多但反例也多；law.b 支撑少但无反例 ⇒ 真实权衡，两者都在前沿，无总分。
    let req = request(
        vec![law("law.a", 2, 1), law("law.b", 1, 0)],
        vec![axis(AXIS_SUPPORT_COUNT, "max", 1.0), axis(AXIS_COUNTEREXAMPLE_COUNT, "min", 1.0)],
    );
    let q = order_laws(req).expect("produces order");
    assert_eq!(q.report.pairwise[0].relation, "tradeoff");
    assert_eq!(q.report.front.len(), 2);
    assert!(law_quality_order_violations(&q).is_empty());
}

#[test]
fn lower_transfer_deviation_dominates() {
    let req = request(
        vec![with_transfer(law("law.a", 1, 0), 0.1), with_transfer(law("law.b", 1, 0), 0.5)],
        vec![axis(AXIS_TRANSFER_DEVIATION, "min", 0.01)],
    );
    let q = order_laws(req).expect("produces order");
    assert_eq!(q.report.front, vec!["law.a"]);
    assert_eq!(q.report.pairwise[0].relation, "dominates");
}

#[test]
fn absent_transfer_is_scope_boundary_not_gap() {
    let req = request(
        vec![with_transfer(law("law.a", 1, 0), 0.1), law("law.b", 1, 0)],
        vec![axis(AXIS_TRANSFER_DEVIATION, "min", 0.01)],
    );
    let q = order_laws(req).expect("produces order");
    let pair = &q.report.pairwise[0];
    assert_eq!(pair.relation, "undetermined");
    assert!(!pair.conditional, "缺席是 scope 边界，不是缺口");
    assert!(pair.left_only.contains(&AXIS_TRANSFER_DEVIATION.to_string()));
}

#[test]
fn declared_domain_width_participates() {
    let mut req = request(
        vec![law("law.a", 1, 0), law("law.b", 1, 0)],
        vec![axis(AXIS_DOMAIN_WIDTH, "max", 1.0)],
    );
    req.domain_widths.insert("law.a".into(), 3.0);
    req.domain_widths.insert("law.b".into(), 1.0);
    let q = order_laws(req).expect("produces order");
    assert_eq!(q.report.front, vec!["law.a"]);
    assert_eq!(q.report.pairwise[0].relation, "dominates");
}

#[test]
fn undeclared_domain_width_is_absent() {
    let req = request(
        vec![law("law.a", 1, 0), law("law.b", 1, 0)],
        vec![axis(AXIS_DOMAIN_WIDTH, "max", 1.0)],
    );
    let q = order_laws(req).expect("produces order");
    // 无声明宽度 ⇒ 该轴对两候选都缺席 ⇒ 无公共轴 ⇒ 不可比（不发明宽度）。
    assert_eq!(q.report.pairwise[0].relation, "undetermined");
    assert!(!q.report.pairwise[0].conditional);
}

#[test]
fn empty_ledger_is_undetermined() {
    let req = request(vec![], vec![axis(AXIS_SUPPORT_COUNT, "max", 1.0)]);
    let error = order_laws(req).expect_err("empty ledger has no order");
    assert!(matches!(error, PropositionError::Undetermined(_)), "{error:?}");
}

#[test]
fn unknown_axis_derives_no_reading() {
    let req = request(
        vec![law("law.a", 2, 0), law("law.b", 1, 0)],
        vec![axis("not_a_quality_axis", "max", 1.0)],
    );
    let q = order_laws(req).expect("produces order");
    assert_eq!(q.report.pairwise[0].relation, "undetermined");
}

#[test]
fn non_finite_width_is_error() {
    let mut req = request(
        vec![law("law.a", 1, 0)],
        vec![axis(AXIS_DOMAIN_WIDTH, "max", 1.0)],
    );
    req.domain_widths.insert("law.a".into(), f64::NAN);
    assert!(order_laws(req).is_err());
}

#[test]
fn zero_quantum_is_error() {
    let req = request(
        vec![law("law.a", 1, 0)],
        vec![axis(AXIS_SUPPORT_COUNT, "max", 0.0)],
    );
    assert!(order_laws(req).is_err());
}

#[test]
fn tampered_front_is_flagged() {
    let req = request(
        vec![law("law.a", 2, 0), law("law.b", 1, 0)],
        vec![axis(AXIS_SUPPORT_COUNT, "max", 1.0)],
    );
    let mut q = order_laws(req).expect("produces order");
    q.report.front = vec!["law.b".into()];
    let violations = law_quality_order_violations(&q);
    assert!(violations.iter().any(|v| v.contains("复算")), "{violations:?}");
}

#[test]
fn intact_quality_order_embeds_inputs() {
    let req = request(
        vec![law("law.a", 2, 0), law("law.b", 1, 0)],
        vec![axis(AXIS_SUPPORT_COUNT, "max", 1.0)],
    );
    let q = order_laws(req).expect("produces order");
    assert_eq!(q.laws.len(), 2);
    assert_eq!(q.axes.len(), 1);
    assert_eq!(q.view, VIEW_STRUCTURE);
    assert!(law_quality_order_violations(&q).is_empty());
}