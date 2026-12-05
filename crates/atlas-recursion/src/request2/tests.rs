//! /2 递归请求的单元测试。
//!
//! 按被测职责拆成若干子模块：共享夹具在根部，能力闭包与测量基在 closure_frontier，
//! 动作排出与报告复算在 actions_and_replay，参照登记与规律撤回在
//! reference_and_revision，仪器失效级联在 instrument，生成环在 generative，
//! 复发触发在 recurrence。

use super::*;

use atlas_proposition::{
    attack_proposition, crystallize_law, define_proposition, AttackRequest, CrystallizeRequest,
    DefineRequest, Domain, Falsifier, Measurement, Provenance, Transfer, AUTHORITY_USER_RATIFIED,
    SCHEMA_TRANSFER,
};

use atlas_proposition::{Law, Proposition};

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

fn survived_attack(p: &Proposition) -> atlas_proposition::Counterexample {
    attack_proposition(AttackRequest {
        proposition: p.clone(),
        artifact: "a1".into(),
        artifact_digest: "sha256:abc".into(),
        measurement: Measurement {
            quantity: "gap".into(),
            value: 1.05,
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
        counterexamples: vec![survived_attack(&proposed_proposition(id))],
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

fn request(layers: &[&str]) -> RecursionRequest2 {
    RecursionRequest2 {
        schema: SCHEMA_RECURSION_REQUEST_2.into(),
        id: "cross.layer".into(),
        round: 1,
        prior_report: None,
        axes: vec![AxisState {
            name: "depth".into(),
            declared: vec!["1".into()],
            observed: vec!["1".into()],
            weight: 1.0,
        }],
        targets: vec![TargetState {
            quantity: "metric".into(),
            required_status: "recovered".into(),
            observed_status: "recovered".into(),
            models: 1,
        }],
        population: vec![SpecState {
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
        scope: RecursionScope {
            kind: crate::SCOPE_AXIS_COVERAGE.into(),
        },
        propositions: vec![],
        laws: vec![],
        instrument: None,
        layers: layers.iter().map(|s| s.to_string()).collect(),
        budget: RecursionBudget {
            max_actions: 16,
            max_new_specs: 8,
            max_measurements: 4,
        },
        meta: Map::new(),
    }
}

fn attest_r3(request: &mut RecursionRequest2) {
    let operations = request
        .closure
        .as_ref()
        .map(|closure| closure.request.operations.clone())
        .or_else(|| {
            request
                .measurement_basis_request
                .as_ref()
                .map(|basis| basis.operations.clone())
        })
        .unwrap_or_default();
    request.catalog_attestation = Some(crate::CatalogAttestation {
        catalog_digest: format!("sha256:{}", "a".repeat(64)),
        composition_digest: format!("sha256:{}", "b".repeat(64)),
        approved_compositions: vec![],
        operations,
    });
}

fn truncated_closure() -> CapabilityClosure {
    let closure_request = atlas_capability::CapabilityClosureRequest {
        schema: atlas_capability::SCHEMA_CLOSURE_REQUEST.into(),
        available: vec!["atlas.value.json/1".into()],
        operations: vec![atlas_capability::OperationSpec {
            id: "test.produce_report".into(),
            component: "test".into(),
            inputs: vec![atlas_capability::OperationPort {
                role: "value".into(),
                schema: "atlas.value.json/1".into(),
                required: true,
                value: None,
            }],
            constraints: vec![],
            output_schema: "atlas.check_report/1".into(),
            read_only: true,
            deterministic: true,
        }],
        max_depth: 0,
        max_nodes: 8,
    };
    atlas_capability::capability_closure(&closure_request)
}

fn law_with_domain(id: &str, domain: Domain) -> Law {
    let mut law = referenceable_law(id);
    law.domain = domain;
    law
}

fn refuted_proposition(id: &str) -> Proposition {
    let mut p = proposed_proposition(id);
    p.status = "refuted".into();
    p
}

// ---- R4：内核自变化 ⇒ 失效重验（T4x）----
use crate::{compute_instrument_state, InstrumentFaces, SCHEMA_INSTRUMENT_FACES};

fn instrument(code_version: &str) -> InstrumentState {
    compute_instrument_state(&InstrumentFaces {
        schema: SCHEMA_INSTRUMENT_FACES.into(),
        catalog: serde_json::json!({"components": ["proposition"]}),
        formulas: vec!["f1".into()],
        rules: vec!["proposition.sound".into()],
        laws: vec![],
        compositions: vec![],
        kernel_version: "1".into(),
        code_version: code_version.into(),
    })
}

fn r4_pair(before: &str, after: &str) -> (RecursionRequest2, RecursionRequest2) {
    let mut prior = request(&["R4"]);
    prior.instrument = Some(instrument(before));
    let mut current = request(&["R4"]);
    current.round = 2;
    current.prior_report = Some(format!("sha256:{}", "0".repeat(64)));
    current.instrument = Some(instrument(after));
    (prior, current)
}

// ---- R3→R4：T34 复发触发（反复出现的缺口种类 ⇒ improve_kernel 提案）----
fn t34_pair() -> (RecursionRequest2, RecursionRequest2) {
    let mut prior = request(&["R1", "R4"]);
    prior.propositions = vec![proposed_proposition("p1")];
    let mut current = request(&["R1", "R4"]);
    current.round = 2;
    current.prior_report = Some(format!("sha256:{}", "0".repeat(64)));
    current.propositions = vec![proposed_proposition("p1")];
    (prior, current)
}

mod actions_and_replay;
mod closure_frontier;
mod generative;
mod instrument;
mod recurrence;
mod reference_and_revision;
