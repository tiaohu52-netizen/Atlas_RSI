//! factor 模块单元测试的共享夹具：能力闭包、提案、台账、策略与探针构造器。
//!
//! 夹具只放在这里，各被测职责的子模块直接复用，保证同一组样本与断言口径一致。

use super::super::*;
use std::collections::BTreeMap;

use atlas_capability::{
    CapabilityClosureRequest, OperationPort, OperationSpec, SCHEMA_CLOSURE_REQUEST,
};

use crate::rsi::debt::inventory_debts;
use crate::rsi::proposals::{
    run_proposals, CapabilityProposal, RsiProposals, RsiProposalsRequest, SCHEMA_RSI_PROPOSALS,
};
use crate::rsi::specimen_round::Policy;
use crate::rsi::virtual_model::VirtualModelSpec;
use super::super::carrier_probe::edit_label;
pub(super) fn empty_closure() -> CapabilityClosureRequest {
    CapabilityClosureRequest {
        schema: SCHEMA_CLOSURE_REQUEST.into(),
        available: vec!["atlas.seed/1".into()],
        operations: vec![],
        max_depth: 4,
        max_nodes: 16,
    }
}

pub(super) fn sample_closure() -> CapabilityClosureRequest {
    CapabilityClosureRequest {
        schema: SCHEMA_CLOSURE_REQUEST.into(),
        available: vec!["atlas.input/1".into()],
        operations: vec![OperationSpec {
            id: "demo.derive".into(),
            component: "demo".into(),
            inputs: vec![OperationPort {
                role: "source".into(),
                schema: "atlas.missing/1".into(),
                required: true,
                value: None,
            }],
            constraints: vec![],
            output_schema: "atlas.derived/1".into(),
            read_only: true,
            deterministic: true,
        }],
        max_depth: 16,
        max_nodes: 256,
    }
}

pub(super) fn empty_proposals() -> RsiProposals {
    run_proposals(&RsiProposalsRequest {
        closure: empty_closure(),
    })
}

pub(super) fn policy() -> Policy {
    Policy {
        layout_weights: BTreeMap::from([("default".to_string(), 1.0)]),
        instrument_utility: BTreeMap::from([("probe".to_string(), 1.0)]),
    }
}

pub(super) fn loop_policy() -> Policy {
    Policy {
        layout_weights: BTreeMap::from([
            ("semantic_median".into(), 1.0),
            ("spectral_structure".into(), 1.0),
            ("nonlinear_representation".into(), 1.0),
        ]),
        instrument_utility: BTreeMap::from([("greedy".into(), 1.0), ("random".into(), 0.5)]),
    }
}

pub(super) fn test_model() -> VirtualModelSpec {
    let mut model = VirtualModelSpec::standard(7);
    model.substrate.train_n = 3;
    model.substrate.sealed_n = 2;
    model.substrate.steps = 2;
    if let Some(representation) = model.trained_representation.as_mut() {
        representation.steps = 1;
        representation.batch = 2;
    }
    model
}

pub(super) fn outcome(
    variant: &str,
    metric: &str,
    kind: &str,
    hypothesis: &str,
    proxy: Option<f64>,
    sealed: Option<f64>,
    baseline: bool,
) -> OutcomeReading {
    OutcomeReading {
        variant: variant.into(),
        metric: metric.into(),
        kind: kind.into(),
        hypothesis: hypothesis.into(),
        proxy,
        sealed,
        split: "sealed".into(),
        is_baseline: baseline,
        status: STATUS_MEASURED.into(),
        note: "test".into(),
    }
}

pub(super) fn mk_probe(id: &str, gap: &str) -> FactorProbe {
    mk_probe_with_cost(id, gap, 1.0)
}

pub(super) fn mk_probe_with_cost(id: &str, gap: &str, cost: f64) -> FactorProbe {
    FactorProbe {
        factor_id: id.into(),
        domain: "storage".into(),
        role: ROLE_CONTEXT.into(),
        layout_key: String::new(),
        target_gap: gap.into(),
        edits: BTreeMap::new(),
        component_edits: BTreeMap::from([("plan".into(), "svd1".into())]),
        metric: "storage.rmse".into(),
        comparator: "lt".into(),
        cost,
        produced_schemas: vec![SCHEMA_STORAGE_REPORT.into()],
        prerequisite_schemas: Vec::new(),
        proxy_score: Some(1.0),
        intervention: INTERVENTION_COMPONENT_MEASUREMENT.into(),
        outcomes: vec![
            outcome(
                "bf16",
                "storage.rmse",
                VARIANT_HYPOTHESIS,
                "plan:bf16",
                Some(1.0),
                Some(1.0),
                true,
            ),
            outcome(
                "svd1",
                "storage.rmse",
                VARIANT_HYPOTHESIS,
                "plan:svd1",
                Some(0.8),
                Some(0.8),
                false,
            ),
        ],
        note: "test".into(),
    }
}

pub(super) fn mk_identical_probe(id: &str, gap: &str) -> FactorProbe {
    let mut probe = mk_probe(id, gap);
    probe.outcomes[1].proxy = Some(1.0);
    probe.outcomes[1].sealed = Some(1.0);
    probe.note = "identical outcomes".into();
    probe
}

pub(super) fn mk_measurement_probe(id: &str, hypotheses: [&str; 2], values: [f64; 2]) -> FactorProbe {
    FactorProbe {
        factor_id: id.into(),
        domain: "storage".into(),
        role: ROLE_CONTEXT.into(),
        layout_key: String::new(),
        target_gap: "measurement".into(),
        edits: BTreeMap::new(),
        component_edits: BTreeMap::from([("plan".into(), "svd1".into())]),
        metric: "storage.rmse".into(),
        comparator: "lt".into(),
        cost: 1.0,
        produced_schemas: vec![SCHEMA_STORAGE_REPORT.into()],
        prerequisite_schemas: Vec::new(),
        proxy_score: Some(values[0]),
        intervention: INTERVENTION_COMPONENT_MEASUREMENT.into(),
        outcomes: vec![
            outcome(
                "first",
                "storage.rmse",
                VARIANT_MEASUREMENT,
                hypotheses[0],
                Some(values[0]),
                Some(values[0]),
                true,
            ),
            outcome(
                "second",
                "storage.rmse",
                VARIANT_MEASUREMENT,
                hypotheses[1],
                Some(values[1]),
                Some(values[1]),
                false,
            ),
        ],
        note: "跨对象 / 定义性读数，不构成竞争假设".into(),
    }
}

pub(super) fn mk_carrier(id: &str, baseline: f64, edited: f64) -> FactorProbe {
    let edits = BTreeMap::from([("median_rule".to_string(), "median_lower".to_string())]);
    let label = edit_label(&edits);
    FactorProbe {
        factor_id: id.into(),
        domain: "virtual_model".into(),
        role: ROLE_CHALLENGE_CARRIER.into(),
        layout_key: "semantic_median".into(),
        target_gap: "virtual_model.median_rule_exact".into(),
        edits,
        component_edits: BTreeMap::new(),
        metric: METRIC_FORMULA_EXACT.into(),
        comparator: "gt".into(),
        cost: 1.0,
        produced_schemas: Vec::new(),
        prerequisite_schemas: Vec::new(),
        proxy_score: Some(baseline),
        intervention: INTERVENTION_DECLARATION_EDIT.into(),
        outcomes: vec![
            outcome(
                "baseline",
                METRIC_FORMULA_EXACT,
                VARIANT_HYPOTHESIS,
                HYPOTHESIS_NULL_NO_EFFECT,
                Some(baseline),
                Some(baseline),
                true,
            ),
            outcome(
                &format!("edit:{label}"),
                METRIC_FORMULA_EXACT,
                VARIANT_HYPOTHESIS,
                &format!("edit:{label}"),
                Some(edited),
                Some(edited),
                false,
            ),
        ],
        note: "test carrier".into(),
    }
}

pub(super) fn cap_prop(
    rank: usize,
    ticket: &str,
    target: &str,
    missing_inputs: Vec<String>,
    unlocks: usize,
) -> CapabilityProposal {
    CapabilityProposal {
        rank,
        ticket_id: ticket.into(),
        target_schema: target.into(),
        debt_kind: "needs_backend".into(),
        resolve_kind: "build_producer".into(),
        remedy_action: "extend_producer".into(),
        registry_handler: "handler".into(),
        authority: "proposal".into(),
        missing_inputs,
        reachable_after: String::new(),
        unlocks,
        rationale: String::new(),
    }
}

pub(super) fn proposals_with(items: Vec<CapabilityProposal>, ledger: DebtLedger) -> RsiProposals {
    RsiProposals {
        schema: SCHEMA_RSI_PROPOSALS.into(),
        request: RsiProposalsRequest {
            closure: empty_closure(),
        },
        ledger,
        proposals: items,
        counts_by_remedy: BTreeMap::new(),
        proposals_digest: String::new(),
    }
}

pub(super) fn ledger_with_tickets(ids: &[&str]) -> DebtLedger {
    let mut ledger = inventory_debts(&sample_closure());
    let template = ledger
        .tickets
        .first()
        .expect("闭环样例闭包应产生至少一个债务工单")
        .clone();
    ledger.tickets = ids
        .iter()
        .map(|id| {
            let mut ticket = template.clone();
            ticket.id = (*id).to_string();
            ticket.status = STATUS_OPEN.into();
            ticket
        })
        .collect();
    ledger
}

pub(super) fn audit_record(
    id: &str,
    proxy_delta: Option<f64>,
    sealed_delta: Option<f64>,
    argmax_proxy: Option<&str>,
    argmax_sealed: Option<&str>,
    status: &str,
) -> FactorAuditRecord {
    FactorAuditRecord {
        factor_id: id.into(),
        round: 0,
        selected_as: None,
        information_gain: 0.0,
        information_gain_status: STATUS_MEASURED.into(),
        information_gain_evidence: String::new(),
        debt_leverage: 0.0,
        debt_leverage_evidence: String::new(),
        proxy_harm_penalty: 0.0,
        calibration_contribution: 0.0,
        total_score: 0.0,
        measured_proxy_delta: proxy_delta,
        measured_sealed_delta: sealed_delta,
        argmax_proxy: argmax_proxy.map(str::to_string),
        argmax_sealed: argmax_sealed.map(str::to_string),
        blind_spot_detected: status == BLIND_DETECTED,
        blind_spot_status: status.into(),
        blind_spot_evidence: String::new(),
    }
}
