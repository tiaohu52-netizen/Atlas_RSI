//! 排序提案测试：全 catalog 表面、杠杆优先、宪法边界（authority=proposal）、复算。

use atlas_capability::{CapabilityClosureRequest, OperationPort, OperationSpec, SCHEMA_CLOSURE_REQUEST};
use serde_json::Value;

use crate::rsi::proposals::*;

fn request(operations: Vec<OperationSpec>, available: Vec<&str>) -> RsiProposalsRequest {
    RsiProposalsRequest {
        closure: CapabilityClosureRequest {
            schema: SCHEMA_CLOSURE_REQUEST.into(),
            available: available.into_iter().map(String::from).collect(),
            operations,
            max_depth: 64,
            max_nodes: 4096,
        },
    }
}

fn op(id: &str, inputs: &[(&str, &str)], output: &str) -> OperationSpec {
    OperationSpec {
        id: id.into(),
        component: id.split('.').next().unwrap_or(id).into(),
        inputs: inputs
            .iter()
            .map(|(role, schema)| OperationPort {
                role: (*role).into(),
                schema: (*schema).into(),
                required: true,
                value: None,
            })
            .collect(),
        constraints: vec![],
        output_schema: output.into(),
        read_only: true,
        deterministic: true,
    }
}

#[test]
fn high_leverage_fact_ranks_first() {
    let ops = vec![
        op("a.derive", &[("r", "fact/low")], "low/1"),
        op("c.derive", &[("r", "fact/high")], "high/1"),
        op("d.use", &[("r", "fact/high")], "useA/1"),
        op("e.use", &[("r", "fact/high")], "useB/1"),
    ];
    let report = run_proposals(&request(ops, vec![]));
    assert_eq!(report.proposals.len(), 2);
    // fact/high 直接解锁 3 个下游量，fact/low 只解锁 1 个：高杠杆先做。
    assert_eq!(report.proposals[0].target_schema, "fact/high");
    assert_eq!(report.proposals[0].unlocks, 3);
    assert_eq!(report.proposals[0].rank, 1);
    assert_eq!(report.proposals[1].target_schema, "fact/low");
    assert_eq!(report.proposals[1].unlocks, 1);
    assert_eq!(report.proposals[1].rank, 2);
    assert!(proposals_violations(&report).is_empty());
}

#[test]
fn every_proposal_is_a_registered_proposal_not_an_execution() {
    let ops = vec![op("a.derive", &[("r", "fact/1")], "derived/1")];
    let report = run_proposals(&request(ops, vec![]));
    for proposal in &report.proposals {
        assert_eq!(proposal.authority, PROPOSAL_AUTHORITY);
        assert_eq!(proposal.remedy_action, "measure_spec");
        assert!(!proposal.registry_handler.is_empty());
    }
    assert!(proposals_violations(&report).is_empty());
}

#[test]
fn tampered_authority_or_rank_is_caught() {
    let ops = vec![
        op("a.derive", &[("r", "fact/low")], "low/1"),
        op("c.derive", &[("r", "fact/high")], "high/1"),
        op("d.use", &[("r", "fact/high")], "useA/1"),
    ];
    let report = run_proposals(&request(ops, vec![]));
    let mut tampered = report.clone();
    tampered.proposals[0].authority = "execute".into();
    assert!(proposals_violations(&tampered)
        .iter()
        .any(|v| v.contains("权威")));
    let mut tampered = report.clone();
    tampered.proposals[0].rank = 99;
    assert!(proposals_violations(&tampered)
        .iter()
        .any(|v| v.contains("rank")));
    let mut tampered = report.clone();
    tampered.proposals_digest = "sha256:forged".into();
    assert!(proposals_violations(&tampered)
        .iter()
        .any(|v| v.contains("摘要")));
}

#[test]
fn seeding_all_facts_empties_the_proposal_queue() {
    let ops = vec![
        op("a.derive", &[("r", "fact/1")], "derived/1"),
        op("b.final", &[("x", "derived/1")], "final/1"),
    ];
    let report = run_proposals(&request(ops, vec!["fact/1"]));
    assert!(report.proposals.is_empty());
    assert!(report.counts_by_remedy.is_empty());
    assert!(proposals_violations(&report).is_empty());
}

/// 真实 313-op 表面：提案张成整个 catalog 能力面，全部排序、注册、可复算。
#[test]
fn real_catalog_surface_proposals_are_ranked_and_sound() {
    let raw = include_str!("../../../fixtures/debt/operation_surface.json");
    let fixture: Value = serde_json::from_str(raw).unwrap();
    let operations: Vec<OperationSpec> =
        serde_json::from_value(fixture["operations"].clone()).unwrap();
    assert_eq!(operations.len(), 313);

    let report = run_proposals(&request(operations, vec![]));
    assert_eq!(report.proposals.len(), report.ledger.tickets.len());
    // 调用入口已不算债；剩余工单（若有）才排成提案。
    assert!(report.ledger.entry_ports > 0 || !report.proposals.is_empty());
    // 连续序号。
    for (index, proposal) in report.proposals.iter().enumerate() {
        assert_eq!(proposal.rank, index + 1);
        assert_eq!(proposal.authority, PROPOSAL_AUTHORITY);
    }
    // 同级（全事实债）内按解锁数降序：杠杆单调不增。
    for pair in report.proposals.windows(2) {
        assert!(pair[0].unlocks >= pair[1].unlocks);
    }
    assert!(proposals_violations(&report).is_empty());
}
/// 债务提案 → 内核改进提案：全部可转换、authority 断开、目标与证据需求一致。
#[test]
fn debt_proposals_convert_to_kernel_improvement_proposals() {
    let ops = vec![
        op("a.derive", &[("r", "fact/low")], "low/1"),
        op("c.derive", &[("r", "fact/high")], "high/1"),
        op("d.use", &[("r", "fact/high")], "useA/1"),
        op("e.use", &[("r", "fact/high")], "useB/1"),
    ];
    let report = run_proposals(&request(ops, vec![]));
    assert!(!report.proposals.is_empty());

    let conversions = debt_proposals_to_improvements(&report).expect("全部债务提案可转换");
    assert_eq!(conversions.len(), report.proposals.len());
    for (improvement, debt) in conversions.iter().zip(&report.proposals) {
        assert_eq!(improvement.id, format!("debt.{}", debt.ticket_id));
        assert_eq!(improvement.target, debt.target_schema);
        assert_eq!(improvement.target_kind, TARGET_KERNEL);
        assert_eq!(improvement.authority, IMPROVEMENT_AUTHORITY);
        assert!(improvement.evidence_requirements.len() >= 2);
        assert!(improvement.claimed_effect.contains(&debt.ticket_id));
        // 转换产物自身过提案闸（转换函数内部已复算；这里再钉一次）。
        assert!(improvement_proposal_violations(improvement).is_empty());
    }
}

/// 篡改 authority 的债务提案转换被拒绝（动作半环不能被桥接打开）。
#[test]
fn tampered_debt_authority_is_rejected_by_bridge() {
    let ops = vec![op("a.derive", &[("r", "fact/1")], "derived/1")];
    let report = run_proposals(&request(ops, vec![]));
    let mut tampered = report.clone();
    tampered.proposals[0].authority = "execute".to_string();
    let error = debt_proposal_to_improvement(&tampered.proposals[0])
        .expect_err("authority 不是 proposal 的债务提案必须被拒绝");
    assert!(error.contains("proposal"), "错误信息应点名权威：{error}");
}
