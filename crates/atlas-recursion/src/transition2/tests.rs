//! /2 跨层状态转移的单元测试。
//!
//! 按被测职责拆成若干子模块：共享夹具在根部，命题状态转移在 proposition_state，
//! 规律台账转移在 law_ledger，生成环在 generative_loop，规律撤回在 revision，
//! 参照登记在 reference，回执与动作绑定在 receipt_binding，
//! 状态重算绑定在 recompute_binding，两轮链在 chain_binding。

use super::*;

use atlas_proposition::{
    accept_reference, attack_proposition, crystallize_law, define_proposition, law_reference,
    propose_revision, AcceptReferenceRequest, AttackRequest, CrystallizeRequest, DefineRequest,
    Domain, Falsifier, Measurement, ProposeRevisionRequest, Provenance, ReferenceRequest, Transfer,
    AUTHORITY_USER_RATIFIED, SCHEMA_TRANSFER, STATUS_REFUTED,
};

use serde_json::Map;

use std::collections::BTreeMap;

fn proposed_proposition(id: &str) -> Proposition {
    define_proposition(DefineRequest {
        id: id.into(),
        statement: "测试命题".into(),
        formula: "gap = f(x)".into(),
        domain: Domain {
            family: "toy".into(),
            axes: BTreeMap::new(),
        },
        falsifier: Falsifier {
            measurement: "gap".into(),
            threshold: 0.1,
            direction: "abs_gt".into(),
        },
    })
    .unwrap()
}

fn refuted_proposition(id: &str) -> Proposition {
    let mut p = proposed_proposition(id);
    p.status = STATUS_REFUTED.into();
    p
}

fn attack_on(p: &Proposition, value: f64) -> atlas_proposition::Counterexample {
    attack_proposition(AttackRequest {
        proposition: p.clone(),
        artifact: "a1".into(),
        artifact_digest: "sha256:abc".into(),
        measurement: Measurement {
            quantity: "gap".into(),
            value,
            uncertainty: Some(0.02),
        },
        expected: 1.0,
        object_axes: Default::default(),
        provenance: Provenance {
            session: "s1".into(),
            operation: "proposition.attack".into(),
        },
    })
    .unwrap()
}

fn proposal_law(id: &str) -> Law {
    let p = proposed_proposition(id);
    crystallize_law(CrystallizeRequest {
        proposition: p,
        counterexamples: vec![attack_on(&proposed_proposition(id), 1.05)],
        transfer: None,
    })
    .unwrap()
}

fn referenceable_law(id: &str) -> Law {
    let mut law = proposal_law(id);
    law.authority = AUTHORITY_USER_RATIFIED.into();
    law.transfer = Some(Transfer {
        schema: SCHEMA_TRANSFER.into(),
        anchor: "anchor".into(),
        deviation: 0.2,
        uncertainty: Some(0.05),
    });
    law
}

fn request_at(
    round: u64,
    layers: &[&str],
    propositions: Vec<Proposition>,
    laws: Vec<Law>,
    prior_report: Option<String>,
) -> RecursionRequest2 {
    RecursionRequest2 {
        schema: SCHEMA_RECURSION_REQUEST_2.into(),
        id: "cross.layer".into(),
        round,
        prior_report,
        axes: vec![crate::AxisState {
            name: "depth".into(),
            declared: vec!["1".into()],
            observed: vec!["1".into()],
            weight: 1.0,
        }],
        targets: vec![crate::TargetState {
            quantity: "metric".into(),
            required_status: "recovered".into(),
            observed_status: "recovered".into(),
            models: 1,
        }],
        population: vec![crate::SpecState {
            spec_id: "s0".into(),
            spec_digest: format!("sha256:{}", "0".repeat(64)),
            axes: BTreeMap::from([("depth".to_string(), "1".to_string())]),
            status: "validated".into(),
        }],
        candidates: vec![],
        closure: None,
        catalog_attestation: None,
        measurement_targets: vec![],
        measurement_basis_request: None,
        scope: crate::RecursionScope {
            kind: crate::SCOPE_AXIS_COVERAGE.into(),
        },
        propositions,
        laws,
        instrument: None,
        layers: layers.iter().map(|s| s.to_string()).collect(),
        budget: crate::RecursionBudget {
            max_actions: 16,
            max_new_specs: 8,
            max_measurements: 4,
        },
        meta: Map::new(),
    }
}

fn digest(seed: &str) -> String {
    format!("sha256:{}", format!("{seed:0<64}"))
}

fn done(kind: &str, subject: &str, payload: ActionPayload) -> ActionReceipt2 {
    ActionReceipt2 {
        kind: kind.into(),
        subject: subject.into(),
        status: RECEIPT_DONE.into(),
        result_ref: "session:s1".into(),
        payload: Some(payload),
        reason: None,
    }
}

fn skipped(kind: &str, subject: &str, reason: &str) -> ActionReceipt2 {
    ActionReceipt2 {
        kind: kind.into(),
        subject: subject.into(),
        status: crate::RECEIPT_SKIPPED.into(),
        result_ref: String::new(),
        payload: None,
        reason: Some(reason.into()),
    }
}

/// 组装一份可校验的转移：动作与 prior_report_digest 取自核重算的本轮报告。
fn build_transition(
    prior: &RecursionRequest2,
    report_prior: Option<&RecursionRequest2>,
    receipts: Vec<ActionReceipt2>,
) -> StateTransition2 {
    let report = crate::next_round_2(report_prior, prior);
    StateTransition2 {
        schema: SCHEMA_STATE_TRANSITION_2.into(),
        id: prior.id.clone(),
        round: prior.round + 1,
        prior: prior.clone(),
        actions: report.actions.clone(),
        receipts,
        next: RecursionRequest2 {
            schema: SCHEMA_RECURSION_REQUEST_2.into(),
            id: prior.id.clone(),
            round: prior.round + 1,
            prior_report: Some(report.report_digest.clone()),
            axes: vec![],
            targets: vec![],
            population: vec![],
            candidates: vec![],
            closure: None,
            catalog_attestation: None,
            measurement_targets: vec![],
            measurement_basis_request: None,
            scope: crate::RecursionScope {
                kind: crate::SCOPE_AXIS_COVERAGE.into(),
            },
            propositions: vec![],
            laws: vec![],
            instrument: None,
            layers: prior.layers.clone(),
            budget: prior.budget.clone(),
            meta: Map::new(),
        },
        prior_report_digest: report.report_digest.clone(),
        report: Some(report),
    }
}

fn finalize(transition: &mut StateTransition2) {
    transition.next = apply_transition_2(
        &transition.prior,
        &transition.actions,
        &transition.receipts,
        &transition.prior_report_digest,
    );
}

mod chain_binding;
mod generative_loop;
mod law_ledger;
mod proposition_state;
mod receipt_binding;
mod recompute_binding;
mod reference;
mod revision;
