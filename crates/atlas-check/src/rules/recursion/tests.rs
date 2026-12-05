//! `recursion.round_sound` 与 `recursion.chain_sound` 的正反例。
//!
//! 每个被测规则族一个子文件；共享夹具（spec / round_request / 仪器面 /
//! 跨层报告 / 改进提案）留在本文件，判据函数只在这里导入一次。

use super::{
    check_gate_evidence_collection_sound, check_improvement_proposal_sound,
    check_improvement_verdict_sound, check_instrument_faces_sound,
    check_instrument_invalidation_sound, check_instrument_state_sound,
    check_kernel_improvement_plan_sound, check_recursion_chain_sound,
    check_recursion_chain_sound_2, check_recursion_registry_sound, check_recursion_round_sound,
    check_recursion_round_sound_2, check_recursion_transition_sound,
    check_recursion_transition_sound_2,
};
use atlas_recursion::{
    next_round, next_round_2, AxisState, ChainCounts, ChainRound, ImprovementProposal,
    RecursionBudget, RecursionChain, RecursionReport, RecursionRequest, RecursionRequest2,
    SpecState, TargetState, IMPROVEMENT_AUTHORITY, SCHEMA_FOUNDRY_CHAIN,
    SCHEMA_IMPROVEMENT_PROPOSAL, SCHEMA_INSTRUMENT_FACES, SCHEMA_RECURSION_REQUEST,
    SCHEMA_RECURSION_REQUEST_2, TARGET_KERNEL,
};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

mod chain;
mod chain2;
mod gate_evidence;
mod instrument;
mod invalidation;
mod kernel_plan;
mod registry;
mod round;
mod round2;
mod transition;
mod transition2;
mod verdict;


fn spec(id: &str, depth: &str, status: &str) -> SpecState {
    SpecState {
        spec_id: id.into(),
        spec_digest: format!("sha256:{}", "a".repeat(64)),
        axes: BTreeMap::from([("depth".to_string(), depth.to_string())]),
        status: status.into(),
    }
}

fn round_request(round: u64, prior: Option<String>) -> RecursionRequest {
    RecursionRequest {
        schema: SCHEMA_RECURSION_REQUEST.into(),
        id: "chain.rule.test".into(),
        round,
        prior_report: prior,
        axes: vec![AxisState {
            name: "depth".into(),
            declared: vec!["1".into()],
            observed: vec!["1".into()],
            weight: 1.0,
        }],
        targets: vec![TargetState {
            quantity: "spectrum".into(),
            required_status: "recovered".into(),
            observed_status: "recovered".into(),
            models: 1,
        }],
        population: vec![spec("s0", "1", "validated")],
        candidates: Vec::new(),
        closure: None,
        scope: Default::default(),
        budget: RecursionBudget {
            max_actions: 4,
            max_new_specs: 2,
            max_measurements: 2,
        },
        meta: Map::new(),
    }
}

fn instrument_faces_value() -> Value {
    json!({
        "schema": SCHEMA_INSTRUMENT_FACES,
        "catalog": {"components": ["proposition"]},
        "formulas": ["f1"],
        "rules": ["proposition.sound"],
        "laws": [],
        "compositions": [],
        "kernel_version": "1",
        "code_version": "build-x"
    })
}

fn minimal_report2() -> Value {
    let req = RecursionRequest2 {
        schema: SCHEMA_RECURSION_REQUEST_2.into(),
        id: "cross.rule".into(),
        round: 1,
        prior_report: None,
        axes: vec![],
        targets: vec![],
        population: vec![],
        candidates: vec![],
        closure: None,
        catalog_attestation: None,
        measurement_targets: vec![],
        measurement_basis_request: None,
        scope: Default::default(),
        propositions: vec![],
        laws: vec![],
        instrument: None,
        layers: vec!["R1".into()],
        budget: RecursionBudget { max_actions: 4, max_new_specs: 2, max_measurements: 2 },
        meta: Map::new(),
    };
    serde_json::to_value(next_round_2(None, &req)).unwrap()
}

fn evidence_proposal(requirements: &[&str]) -> ImprovementProposal {
    ImprovementProposal {
        schema: SCHEMA_IMPROVEMENT_PROPOSAL.into(),
        id: "imp.check.1".into(),
        target: "kernel:recursion".into(),
        target_kind: TARGET_KERNEL.into(),
        claimed_effect: "声明轴进入计算图且证据足够".into(),
        equivalence_risk: "可能改变既有读数".into(),
        evidence_requirements: requirements.iter().map(|item| item.to_string()).collect(),
        authority: IMPROVEMENT_AUTHORITY.into(),
        provenance: "test:check".into(),
    }
}
