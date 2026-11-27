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

#[test]
fn r0_covered_is_quiet() {
    let report = next_round_2(None, &request(&["R0"]));
    assert!(report.convergence.converged);
    assert!(report.gaps.is_empty());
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

#[test]
fn r0_scope_does_not_consume_r3_closure_frontier() {
    let mut req = request(&["R0"]);
    req.closure = Some(truncated_closure());

    let report = next_round_2(None, &req);

    assert!(report.convergence.converged);
    assert!(report.gaps.is_empty());
}

#[test]
fn r3_scope_consumes_closure_frontier_once_even_with_r0() {
    let mut r3 = request(&["R3"]);
    r3.closure = Some(truncated_closure());
    attest_r3(&mut r3);
    let r3_report = next_round_2(None, &r3);
    assert!(!r3_report.convergence.converged);
    assert_eq!(
        r3_report
            .gaps
            .iter()
            .filter(|gap| gap.kind == "closure_truncated")
            .count(),
        1
    );

    let mut both = request(&["R0", "R3"]);
    both.closure = r3.closure;
    attest_r3(&mut both);
    let both_report = next_round_2(None, &both);
    assert!(!both_report.convergence.converged);
    assert_eq!(
        both_report
            .gaps
            .iter()
            .filter(|gap| gap.kind == "closure_truncated")
            .count(),
        1
    );
    assert!(both_report
        .gaps
        .iter()
        .any(|gap| gap.kind == "measurement_basis_missing"));
}

#[test]
fn r3_does_not_converge_without_measurement_basis_for_targets() {
    let mut req = request(&["R3"]);
    req.closure = Some(atlas_capability::capability_closure(
        &atlas_capability::CapabilityClosureRequest {
            schema: atlas_capability::SCHEMA_CLOSURE_REQUEST.into(),
            available: vec!["atlas.value.json/1".into()],
            operations: vec![],
            max_depth: 1,
            max_nodes: 1,
        },
    ));
    attest_r3(&mut req);
    let report = next_round_2(None, &req);
    assert!(!report.convergence.converged);
    assert!(report
        .gaps
        .iter()
        .any(|gap| gap.kind == "measurement_basis_missing"));
}

/// 声明 R3 但既无 closure 也无测量基请求：核必须如实产出具名缺口，且这份
/// 「诚实缺失」报告没有能力主张，缺 attestation 也要通过违例核（fail-closed
/// 只针对有主张的报告）。
#[test]
fn r3_with_no_capability_claim_reports_missing_honestly() {
    let report = next_round_2(None, &request(&["R3"]));
    assert!(!report.convergence.converged);
    assert_eq!(report.gaps[0].kind, "closure_missing");
    assert_eq!(report.actions[0].kind, "refresh_closure");
    assert!(report
        .gaps
        .iter()
        .any(|gap| gap.kind == "measurement_basis_missing"));
    assert!(crate::recursion_violations_2(&report).is_empty());
}

#[test]
fn r3_converges_when_catalog_bound_basis_covers_targets() {
    let operation = atlas_capability::OperationSpec {
        id: "test.metric".into(),
        component: "test".into(),
        inputs: vec![atlas_capability::OperationPort {
            role: "value".into(),
            schema: "l1.metric/1".into(),
            required: true,
            value: None,
        }],
        constraints: vec![],
        output_schema: "metric/1".into(),
        read_only: true,
        deterministic: true,
    };
    let mut req = request(&["R3"]);
    req.measurement_targets = vec!["metric/1".into()];
    req.closure = Some(atlas_capability::capability_closure(
        &atlas_capability::CapabilityClosureRequest {
            schema: atlas_capability::SCHEMA_CLOSURE_REQUEST.into(),
            available: vec!["l1.metric/1".into()],
            operations: vec![operation.clone()],
            max_depth: 4,
            max_nodes: 8,
        },
    ));
    req.measurement_basis_request = Some(atlas_capability::MeasurementBasisRequest {
        schema: atlas_capability::SCHEMA_MEASUREMENT_BASIS_REQUEST.into(),
        candidates: vec!["l1.metric/1".into()],
        targets: vec!["metric/1".into()],
        operations: vec![operation.clone()],
        exact_limit: 4,
    });
    req.catalog_attestation = Some(crate::CatalogAttestation {
        catalog_digest: format!("sha256:{}", "a".repeat(64)),
        composition_digest: format!("sha256:{}", "b".repeat(64)),
        approved_compositions: vec![],
        operations: vec![operation],
    });

    let report = next_round_2(None, &req);

    assert!(report.convergence.converged, "{:?}", report.gaps);
    assert_eq!(
        report
            .measurement_basis
            .as_ref()
            .map(|basis| basis.complete),
        Some(true)
    );
    assert!(
        report.measurement_basis.as_ref().unwrap().plan["metric/1"]
            .nodes
            .len()
            > 0
    );
    assert!(recursion_violations_2(&report).is_empty());
}

#[test]
fn r3_measurement_basis_must_cover_the_declared_targets() {
    let mut req = request(&["R3"]);
    req.closure = Some(atlas_capability::capability_closure(
        &atlas_capability::CapabilityClosureRequest {
            schema: atlas_capability::SCHEMA_CLOSURE_REQUEST.into(),
            available: vec!["atlas.value.json/1".into()],
            operations: vec![],
            max_depth: 1,
            max_nodes: 1,
        },
    ));
    req.measurement_targets = vec!["metric".into()];
    req.measurement_basis_request = Some(atlas_capability::MeasurementBasisRequest {
        schema: atlas_capability::SCHEMA_MEASUREMENT_BASIS_REQUEST.into(),
        candidates: vec!["l1.metric/1".into()],
        targets: vec!["different.target/1".into()],
        operations: vec![],
        exact_limit: 4,
    });
    attest_r3(&mut req);
    let report = next_round_2(None, &req);
    assert!(!report.convergence.converged);
    assert!(report
        .gaps
        .iter()
        .any(|gap| gap.kind == "measurement_basis_incomplete"));
}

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

fn law_with_domain(id: &str, domain: Domain) -> Law {
    let mut law = referenceable_law(id);
    law.domain = domain;
    law
}

#[test]
fn referenceable_law_covering_proposition_emits_register_reference() {
    let mut req = request(&["R2"]);
    req.propositions = vec![proposed_proposition("p1")];
    req.laws = vec![referenceable_law("p2")];
    let report = next_round_2(None, &req);
    assert!(report
        .gaps
        .iter()
        .any(|g| g.kind == "reference_available" && g.subject == "proposition:p1"));
    assert!(report
        .actions
        .iter()
        .any(|a| a.kind == "register_reference" && a.subject == "proposition:p1"));
    assert!(recursion_violations_2(&report).is_empty());
}

#[test]
fn non_covering_law_does_not_emit_register_reference() {
    let mut req = request(&["R2"]);
    req.propositions = vec![proposed_proposition("p1")];
    // 规律域受限（norm_kind=rmsnorm），命题域不限定 ⇒ 规律域不覆盖命题域，不外推。
    let restricted = Domain {
        family: "toy".into(),
        axes: BTreeMap::from([("norm_kind".to_string(), vec!["rmsnorm".to_string()])]),
    };
    req.laws = vec![law_with_domain("p2", restricted)];
    let report = next_round_2(None, &req);
    assert!(!report
        .actions
        .iter()
        .any(|a| a.kind == "register_reference"));
    assert!(!report.gaps.iter().any(|g| g.kind == "reference_available"));
}

#[test]
fn register_reference_is_deduped_per_proposition() {
    let mut req = request(&["R2"]);
    req.propositions = vec![proposed_proposition("p1")];
    req.laws = vec![referenceable_law("p2"), referenceable_law("p3")];
    let report = next_round_2(None, &req);
    let count = report
        .actions
        .iter()
        .filter(|a| a.kind == "register_reference" && a.subject == "proposition:p1")
        .count();
    assert_eq!(count, 1);
    assert!(recursion_violations_2(&report).is_empty());
}

#[test]
fn decided_proposition_is_not_targeted_by_reference() {
    let mut req = request(&["R2"]);
    let mut p = proposed_proposition("p1");
    p.status = "survived".into();
    req.propositions = vec![p];
    req.laws = vec![referenceable_law("p2")];
    let report = next_round_2(None, &req);
    assert!(!report
        .actions
        .iter()
        .any(|a| a.kind == "register_reference"));
}

fn refuted_proposition(id: &str) -> Proposition {
    let mut p = proposed_proposition(id);
    p.status = "refuted".into();
    p
}

#[test]
fn refuted_proposition_implicating_law_emits_revise_law() {
    let mut req = request(&["R1"]);
    req.propositions = vec![refuted_proposition("p1")];
    req.laws = vec![proposal_law("p1")];
    let report = next_round_2(None, &req);
    assert!(report
        .gaps
        .iter()
        .any(|g| g.kind == "law_refuted" && g.subject == "proposition:p1"));
    assert!(report
        .actions
        .iter()
        .any(|a| a.kind == "revise_law" && a.subject == "proposition:p1"));
    assert!(!report.convergence.converged);
    assert!(recursion_violations_2(&report).is_empty());
}

#[test]
fn refuted_proposition_without_implicated_law_is_quiet() {
    let mut req = request(&["R1"]);
    req.propositions = vec![refuted_proposition("p1")];
    req.laws = vec![];
    let report = next_round_2(None, &req);
    assert!(!report.actions.iter().any(|a| a.kind == "revise_law"));
    assert!(!report.gaps.iter().any(|g| g.kind == "law_refuted"));
    assert!(report.convergence.converged);
}

#[test]
fn non_covering_law_is_not_implicated_by_refutation() {
    let mut req = request(&["R1"]);
    req.propositions = vec![refuted_proposition("p1")];
    // 规律域受限（norm_kind=rmsnorm），命题域不限定 ⇒ 规律域不覆盖命题域，不牵连。
    let restricted = Domain {
        family: "toy".into(),
        axes: BTreeMap::from([("norm_kind".to_string(), vec!["rmsnorm".to_string()])]),
    };
    req.laws = vec![law_with_domain("p2", restricted)];
    let report = next_round_2(None, &req);
    assert!(!report.actions.iter().any(|a| a.kind == "revise_law"));
}

#[test]
fn survived_proposition_does_not_emit_revise_law() {
    let mut req = request(&["R1"]);
    let mut p = proposed_proposition("p1");
    p.status = "survived".into();
    req.propositions = vec![p];
    req.laws = vec![proposal_law("p1")];
    let report = next_round_2(None, &req);
    assert!(!report.actions.iter().any(|a| a.kind == "revise_law"));
}

#[test]
fn revise_law_is_deduped_per_proposition() {
    let mut req = request(&["R1"]);
    req.propositions = vec![refuted_proposition("p1")];
    req.laws = vec![proposal_law("p1"), proposal_law("p2")];
    let report = next_round_2(None, &req);
    let count = report
        .actions
        .iter()
        .filter(|a| a.kind == "revise_law" && a.subject == "proposition:p1")
        .count();
    assert_eq!(count, 1);
    assert!(recursion_violations_2(&report).is_empty());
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

#[test]
fn instrument_change_produces_revalidate_action() {
    let (prior, current) = r4_pair("build-a", "build-b");
    let report = next_round_2(Some(&prior), &current);
    assert!(!report.convergence.converged);
    assert!(report
        .gaps
        .iter()
        .any(|g| g.kind == "instrument_changed" && g.subject == "instrument:self"));
    assert!(report
        .actions
        .iter()
        .any(|a| a.kind == "revalidate_instrument" && a.subject == "instrument:self"));
    assert!(recursion_violations_2(&report).is_empty());
}

#[test]
fn stable_instrument_is_quiet() {
    let (prior, current) = r4_pair("build-a", "build-a");
    let report = next_round_2(Some(&prior), &current);
    assert!(report.convergence.converged);
    assert!(report.gaps.is_empty());
    assert!(recursion_violations_2(&report).is_empty());
}

#[test]
fn first_round_instrument_is_quiet() {
    let mut current = request(&["R4"]);
    current.instrument = Some(instrument("build-a"));
    let report = next_round_2(None, &current);
    assert!(report.convergence.converged);
    assert!(!report.gaps.iter().any(|g| g.kind == "instrument_changed"));
}

#[test]
fn instrument_change_without_r4_layer_is_quiet() {
    let (prior, mut current) = r4_pair("build-a", "build-b");
    current.layers = vec!["R0".into()];
    let report = next_round_2(Some(&prior), &current);
    assert!(!report.gaps.iter().any(|g| g.kind == "instrument_changed"));
    assert!(!report
        .actions
        .iter()
        .any(|a| a.kind == "revalidate_instrument"));
}

#[test]
fn absent_instrument_is_quiet() {
    let prior = request(&["R4"]);
    let mut current = request(&["R4"]);
    current.round = 2;
    current.prior_report = Some(format!("sha256:{}", "0".repeat(64)));
    let report = next_round_2(Some(&prior), &current);
    assert!(report.convergence.converged);
    assert!(!report.gaps.iter().any(|g| g.kind == "instrument_changed"));
}

#[test]
fn rule_face_change_also_triggers_revalidate() {
    let (prior, mut current) = r4_pair("build-a", "build-a");
    let mut faces = InstrumentFaces {
        schema: SCHEMA_INSTRUMENT_FACES.into(),
        catalog: serde_json::json!({"components": ["proposition"]}),
        formulas: vec!["f1".into()],
        rules: vec!["proposition.sound".into()],
        laws: vec![],
        compositions: vec![],
        kernel_version: "1".into(),
        code_version: "build-a".into(),
    };
    faces.rules.push("recursion.transition_sound".into());
    current.instrument = Some(compute_instrument_state(&faces));
    let report = next_round_2(Some(&prior), &current);
    assert!(report.gaps.iter().any(|g| g.kind == "instrument_changed"));
    assert!(report.gaps.iter().any(|g| g.detail.contains("rule_digest")));
    assert!(recursion_violations_2(&report).is_empty());
}

#[test]
fn tampered_r4_report_is_flagged_by_recompute() {
    let (prior, current) = r4_pair("build-a", "build-b");
    let mut report = next_round_2(Some(&prior), &current);
    report.gaps.retain(|g| g.kind != "instrument_changed");
    let violations = recursion_violations_2(&report);
    assert!(
        violations.iter().any(|v| v.contains("复算")),
        "{violations:?}"
    );
}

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
