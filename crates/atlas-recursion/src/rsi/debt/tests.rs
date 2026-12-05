//! 债务台账测试：解决路径硬规则、销账重算、真实 313-op 表面盘点。

use atlas_capability::{CapabilityClosureRequest, OperationSpec, SCHEMA_CLOSURE_REQUEST};
use serde_json::Value;

use crate::rsi::debt::*;

fn request(operations: Vec<OperationSpec>, available: Vec<&str>) -> CapabilityClosureRequest {
    CapabilityClosureRequest {
        schema: SCHEMA_CLOSURE_REQUEST.into(),
        available: available.into_iter().map(String::from).collect(),
        operations,
        max_depth: 64,
        max_nodes: 4096,
    }
}

fn op(id: &str, inputs: &[(&str, &str)], output: &str) -> OperationSpec {
    OperationSpec {
        id: id.into(),
        component: id.split('.').next().unwrap_or(id).into(),
        inputs: inputs
            .iter()
            .map(|(role, schema)| atlas_capability::OperationPort {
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
fn inventory_fact_debt_has_resolution_path() {
    let ops = vec![
        op("a.derive", &[("measurement", "fact/1")], "derived/1"),
        op("b.final", &[("x", "derived/1")], "final/1"),
    ];
    let ledger = inventory_debts(&request(ops, vec![]));
    assert_eq!(ledger.tickets.len(), 1);
    let ticket = &ledger.tickets[0];
    assert_eq!(ticket.kind, DEBT_MISSING);
    assert_eq!(ticket.id, "missing:fact/1");
    assert_eq!(ticket.resolution.kind, RESOLVE_MEASURE);
    assert!(!ticket.resolution.remedy_action.is_empty());
    assert!(!ticket.resolution.reachable_after.is_empty());
    assert_eq!(ticket.status, STATUS_OPEN);
    assert_eq!(ledger.entry_ports, 0);
    assert!(debt_ledger_violations(&ledger).is_empty());
}

#[test]
fn request_port_and_value_primitives_are_entry_ports_not_debts() {
    let ops = vec![
        op("a.derive", &[("request", "atlas.derive_request/1")], "derived/1"),
        op("b.mix", &[("tolerance", "atlas.value.number/1")], "mixed/1"),
        op("c.load", &[("model", "atlas.model_ref/1")], "loaded/1"),
        op("d.inner", &[("measurement", "fact/1")], "inner/1"),
    ];
    let ledger = inventory_debts(&request(ops, vec![]));
    // 三个入口不建工单；唯一工单是内部事实 fact/1。
    assert_eq!(ledger.entry_ports, 3);
    assert_eq!(ledger.tickets.len(), 1);
    assert_eq!(ledger.tickets[0].id, "missing:fact/1");
    assert!(debt_ledger_violations(&ledger).is_empty());
}

#[test]
fn seed_caller_roots_fills_available_and_clears_entry_debts() {
    let ops = vec![
        op("a.derive", &[("request", "atlas.derive_request/1")], "derived/1"),
        op("d.inner", &[("measurement", "fact/1")], "inner/1"),
    ];
    let mut closure = request(ops, vec![]);
    let added = seed_caller_roots(&mut closure);
    assert_eq!(added, 1);
    assert!(closure.available.contains(&"atlas.derive_request/1".to_string()));
    let ledger = inventory_debts(&closure);
    // 入口已持有；剩下的唯一工单是内部事实。
    assert_eq!(ledger.entry_ports, 1);
    assert_eq!(ledger.tickets.len(), 1);
    assert_eq!(ledger.tickets[0].id, "missing:fact/1");
    // 再 seed 一次不重复注入。
    assert_eq!(seed_caller_roots(&mut closure), 0);
}

#[test]
fn seeding_the_fact_makes_everything_exhaustible() {
    let ops = vec![
        op("a.derive", &[("measurement", "fact/1")], "derived/1"),
        op("b.final", &[("x", "derived/1")], "final/1"),
    ];
    // 持有事实后：无债，且两个派生量都可穷尽计算（零模型加载）。
    let ledger = inventory_debts(&request(ops, vec!["fact/1"]));
    assert!(ledger.tickets.is_empty());
    assert_eq!(ledger.counts.reachable, 2);
    assert_eq!(ledger.burn.burn_rate, 1.0);
    assert!(debt_ledger_violations(&ledger).is_empty());
}

#[test]
fn ticket_without_resolution_path_is_a_defect() {
    let ops = vec![op("a.derive", &[("measurement", "fact/1")], "derived/1")];
    let mut ledger = inventory_debts(&request(ops, vec![]));
    ledger.tickets[0].resolution.remedy_action = String::new();
    let violations = debt_ticket_violations(&ledger.tickets[0]);
    assert!(violations.iter().any(|v| v.contains("remedy_action")));
    ledger.tickets[0].resolution.reachable_after = String::new();
    assert!(debt_ticket_violations(&ledger.tickets[0])
        .iter()
        .any(|v| v.contains("reachable_after")));
}

#[test]
fn resolved_requires_evidence_and_boundary_requires_boundary_path() {
    let ops = vec![op("a.derive", &[("measurement", "fact/1")], "derived/1")];
    let mut ledger = inventory_debts(&request(ops, vec![]));
    ledger.tickets[0].status = STATUS_RESOLVED.into();
    assert!(debt_ticket_violations(&ledger.tickets[0])
        .iter()
        .any(|v| v.contains("resolved 必须带消除证据")));
    ledger.tickets[0].status = STATUS_BOUNDARY.into();
    ledger.tickets[0].evidence = Some("sha256:boundary".into());
    // 事实债不是数学边界：boundary_proven 必须配 boundary_statement 路径。
    assert!(debt_ticket_violations(&ledger.tickets[0])
        .iter()
        .any(|v| v.contains("boundary_statement")));
}

#[test]
fn tampered_counts_burn_digest_are_caught() {
    let ops = vec![op("a.derive", &[("measurement", "fact/1")], "derived/1")];
    let ledger = inventory_debts(&request(ops, vec![]));
    let mut tampered = ledger.clone();
    tampered.counts.total = 999;
    assert!(debt_ledger_violations(&tampered).iter().any(|v| v.contains("计数")));
    let mut tampered = ledger.clone();
    tampered.burn.burn_rate = 0.5;
    assert!(debt_ledger_violations(&tampered).iter().any(|v| v.contains("燃烧")));
    let mut tampered = ledger.clone();
    tampered.ledger_digest = "sha256:forged".into();
    assert!(debt_ledger_violations(&tampered).iter().any(|v| v.contains("摘要")));
}

#[test]
fn resolve_ticket_burns_debt_and_recomputes() {
    let ops = vec![op("a.derive", &[("measurement", "fact/1")], "derived/1")];
    let ledger = inventory_debts(&request(ops, vec![]));
    assert_eq!(ledger.burn.burned, 0);
    // 空手销账被拒。
    assert!(resolve_ticket(&ledger, "missing:fact/1", "", false).is_err());
    // 不存在的工单被拒。
    assert!(resolve_ticket(&ledger, "missing:nope", "sha256:x", false).is_err());
    let burned = resolve_ticket(&ledger, "missing:fact/1", "sha256:measured", false).unwrap();
    assert_eq!(burned.burn.burned, 1);
    assert_eq!(burned.burn.open, 0);
    assert_eq!(burned.burn.burn_rate, 1.0);
    assert_eq!(burned.tickets[0].status, STATUS_RESOLVED);
    // 销账后台账仍然自洽（计数 / 燃烧 / 摘要都重算）。
    assert!(debt_ledger_violations(&burned).is_empty());
}

#[test]
fn engineering_debt_ticket_structure_is_sound() {
    let ticket = DebtTicket {
        schema: SCHEMA_DEBT_TICKET.into(),
        id: "needs_backend:out/1".into(),
        kind: DEBT_NEEDS_BACKEND.into(),
        locus: "comp.op".into(),
        missing: "out/1 在闭包前沿".into(),
        resolution: ResolutionPath {
            kind: RESOLVE_BUILD_PRODUCER.into(),
            remedy_action: "extend_producer".into(),
            producer: Some("comp.op".into()),
            missing_inputs: vec!["in/1".into()],
            reachable_after: "out/1".into(),
        },
        status: STATUS_OPEN.into(),
        evidence: None,
    };
    assert!(debt_ticket_violations(&ticket).is_empty());
    let mut bad = ticket.clone();
    bad.resolution.missing_inputs.clear();
    assert!(debt_ticket_violations(&bad).iter().any(|v| v.contains("缺失的输入边")));
}

/// 真实表面盘点：2026-11-15 catalog 快照的 313 个 operation。
/// 这是任务「三态债务盘点」的可复算证据：每张工单都带解决路径，台账自洽。
#[test]
fn real_catalog_surface_inventory_is_sound() {
    let raw = include_str!("../../../fixtures/debt/operation_surface.json");
    let fixture: Value = serde_json::from_str(raw).unwrap();
    let operations: Vec<OperationSpec> =
        serde_json::from_value(fixture["operations"].clone()).unwrap();
    assert_eq!(operations.len(), 313);

    // 空手持：调用入口不建工单；剩余工单都带解决路径。
    let ledger = inventory_debts(&request(operations.clone(), vec![]));
    assert!(ledger.entry_ports > 0, "应识别出调用入口");
    assert_eq!(
        ledger.counts.total,
        ledger.counts.missing + ledger.counts.needs_backend + ledger.counts.undetermined
    );
    for ticket in &ledger.tickets {
        assert!(!ticket.resolution.remedy_action.is_empty(), "{} 缺补救动作", ticket.id);
        assert!(!ticket.resolution.reachable_after.is_empty(), "{} 缺可达声明", ticket.id);
        assert!(debt_ticket_violations(ticket).is_empty(), "{} 非法", ticket.id);
        // 工单不得是白名单入口或 value 原始值。
        let schema = ticket.id.split_once(':').map(|(_, s)| s).unwrap_or("");
        assert!(
            !CALLER_ROOT_SCHEMAS.contains(&schema) && !schema.starts_with("atlas.value."),
            "调用入口 `{schema}` 不应成为工单"
        );
    }
    assert!(debt_ledger_violations(&ledger).is_empty());

    // 持有全部外部事实后：可穷尽计算面 > 0（零模型加载即可派生）。
    let produced: std::collections::BTreeSet<&str> =
        operations.iter().map(|o| o.output_schema.as_str()).collect();
    let mut external: Vec<String> = Vec::new();
    for operation in &operations {
        for port in &operation.inputs {
            if port.required && !produced.contains(port.schema.as_str()) {
                external.push(port.schema.clone());
            }
        }
    }
    external.sort();
    external.dedup();
    let seeded: Vec<&str> = external.iter().map(String::as_str).collect();
    let full = inventory_debts(&request(operations.clone(), seeded));
    assert!(full.counts.reachable > 0, "持有外部事实后应有可穷尽派生面");
    assert!(debt_ledger_violations(&full).is_empty());

    // 注入调用入口后：入口不再是工单；剩余工单（若有）是内部缺口。
    let mut work = request(operations, vec![]);
    let added = seed_caller_roots(&mut work);
    assert!(added > 0, "应能从 313-op 表面识别并注入调用入口");
    let after = inventory_debts(&work);
    assert!(after.entry_ports >= added);
    assert!(debt_ledger_violations(&after).is_empty());
}