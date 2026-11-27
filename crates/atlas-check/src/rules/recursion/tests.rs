//! `recursion.round_sound` 与 `recursion.chain_sound` 的正反例。

use super::{
    check_recursion_chain_sound, check_recursion_chain_sound_2,
    check_recursion_transition_sound_2, check_recursion_round_sound,
};
use atlas_recursion::{
    next_round, AxisState, ChainCounts, ChainRound, RecursionBudget, RecursionChain,
    RecursionReport, RecursionRequest, SpecState, TargetState, SCHEMA_FOUNDRY_CHAIN,
    SCHEMA_RECURSION_REQUEST,
};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

fn spec(id: &str, depth: &str, status: &str) -> SpecState {
    SpecState {
        spec_id: id.into(),
        spec_digest: format!("sha256:{}", "a".repeat(64)),
        axes: BTreeMap::from([("depth".to_string(), depth.to_string())]),
        status: status.into(),
    }
}

fn valid_report_value() -> serde_json::Value {
    let request = RecursionRequest {
        schema: SCHEMA_RECURSION_REQUEST.into(),
        id: "rule.test".into(),
        round: 1,
        prior_report: None,
        axes: vec![AxisState {
            name: "depth".into(),
            declared: vec!["1".into(), "2".into()],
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
        candidates: vec![spec("s1", "2", "planned")],
        closure: None,
        scope: Default::default(),
        budget: RecursionBudget {
            max_actions: 4,
            max_new_specs: 2,
            max_measurements: 2,
        },
        meta: Map::new(),
    };
    serde_json::to_value(next_round(&request)).unwrap()
}

#[test]
fn kernel_output_passes_the_rule() {
    assert!(check_recursion_round_sound(&valid_report_value()).is_empty());
}

#[test]
fn hand_edited_actions_fail_the_rule() {
    let mut value = valid_report_value();
    let actions = value
        .get_mut("actions")
        .and_then(serde_json::Value::as_array_mut)
        .expect("报告应有动作");
    actions.clear();
    value["budget_used"]["actions"] = json!(0);
    let violations = check_recursion_round_sound(&value);
    assert!(!violations.is_empty());
    assert!(violations
        .iter()
        .any(|violation| violation.message.contains("复算")));
}

#[test]
fn claimed_convergence_without_evidence_fails() {
    let mut value = valid_report_value();
    value["convergence"]["converged"] = json!(true);
    value["gaps"] = json!([]);
    value["convergence"]["open_gaps"] = json!(0);
    let violations = check_recursion_round_sound(&value);
    assert!(!violations.is_empty());
}

#[test]
fn malformed_payload_is_reported_not_panicked() {
    let violations = check_recursion_round_sound(&json!({"schema": "atlas.recursion_report/1"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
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

fn chain_value() -> Value {
    let first = next_round(&round_request(1, None));
    let second = next_round(&round_request(2, Some(first.report_digest.clone())));
    let entry = |report: &RecursionReport| ChainRound {
        round: report.round,
        request: format!("round_{}.request.json", report.round),
        report_ref: format!("round_{}.report.json", report.round),
        request_digest: report.request_digest.clone(),
        report_digest: report.report_digest.clone(),
        next_state_digest: report.next_state_digest.clone(),
        gaps: report.gaps.iter().map(|gap| gap.kind.clone()).collect(),
        actions: report.actions.len() as u64,
        converged: report.convergence.converged,
        report: Some(report.clone()),
    };
    let chain = RecursionChain {
        schema: SCHEMA_FOUNDRY_CHAIN.into(),
        generator: "foundry_fictional.py".into(),
        generator_version: "2".into(),
        counts: ChainCounts {
            rounds: 2,
            converged: 2,
        },
        chain_linked: true,
        rounds: vec![entry(&first), entry(&second)],
    };
    serde_json::to_value(chain).unwrap()
}

#[test]
fn kernel_chain_passes_the_rule() {
    let violations = check_recursion_chain_sound(&chain_value());
    assert_eq!(violations.len(), 0, "{violations:?}");
}

#[test]
fn chain_without_embedded_report_fails() {
    let mut value = chain_value();
    value["rounds"][1]["report"] = Value::Null;
    let violations = check_recursion_chain_sound(&value);
    assert!(!violations.is_empty());
    assert!(violations
        .iter()
        .any(|violation| violation.message.contains("缺少内嵌报告")));
}

#[test]
fn broken_chain_link_fails() {
    let mut value = chain_value();
    value["rounds"][1]["report"]["request"]["prior_report"] = json!("f".repeat(64));
    let violations = check_recursion_chain_sound(&value);
    assert!(!violations.is_empty());
    assert!(violations.iter().any(|violation| {
        violation.message.contains("prior_report") && violation.message.contains("不一致")
    }));
}

#[test]
fn malformed_chain_is_reported_not_panicked() {
    let violations = check_recursion_chain_sound(&json!({"schema": "atlas.foundry_recursion_chain/1"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}

// ---- recursion.transition_sound ----

use super::check_recursion_transition_sound;
use atlas_recursion::{
    apply_transition, ActionReceipt, StateTransition, RECEIPT_DONE, SCHEMA_STATE_TRANSITION,
};

fn transition_prior() -> RecursionRequest {
    let mut req = round_request(1, None);
    req.axes = vec![AxisState {
        name: "depth".into(),
        declared: vec!["1".into(), "2".into()],
        observed: vec!["1".into()],
        weight: 1.0,
    }];
    req.candidates = vec![spec("s1", "2", "planned")];
    req
}

fn transition_value() -> Value {
    let prior = transition_prior();
    let actions = next_round(&prior).actions;
    let receipts: Vec<ActionReceipt> = actions
        .iter()
        .map(|a| {
            let id = a.subject.strip_prefix("spec:").unwrap();
            let mut s = prior.candidates.iter().find(|c| c.spec_id == id).unwrap().clone();
            s.status = "cast".into();
            ActionReceipt {
                kind: a.kind.clone(),
                subject: a.subject.clone(),
                status: RECEIPT_DONE.into(),
                result_ref: "artifact:sha256:abc".into(),
                spec: Some(s),
                target: None,
                closure: None,
                reason: None,
            }
        })
        .collect();
    let digest = format!("sha256:{}", "c".repeat(64));
    let next = apply_transition(&prior, &actions, &receipts, &digest);
    let t = StateTransition {
        schema: SCHEMA_STATE_TRANSITION.into(),
        id: prior.id.clone(),
        round: 2,
        prior,
        actions,
        receipts,
        next,
        prior_report_digest: digest,
    };
    serde_json::to_value(t).unwrap()
}

#[test]
fn valid_transition_passes_the_rule() {
    let violations = check_recursion_transition_sound(&transition_value());
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn smuggled_population_fails_the_rule() {
    let mut value = transition_value();
    value["next"]["population"].as_array_mut().unwrap().push(json!({
        "spec_id": "smuggled",
        "spec_digest": format!("sha256:{}", "d".repeat(64)),
        "axes": {"depth": "2"},
        "status": "validated"
    }));
    let violations = check_recursion_transition_sound(&value);
    assert!(violations.iter().any(|v| v.message.contains("跨轮状态绑定")), "{violations:?}");
}

#[test]
fn malformed_transition_is_reported_not_panicked() {
    let violations =
        check_recursion_transition_sound(&json!({"schema": "atlas.state_transition/1"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}

// ---- recursion.registry_sound ----

use super::check_recursion_registry_sound;
use atlas_recursion::builtin_registry;

#[test]
fn builtin_registry_passes_the_rule() {
    let value = serde_json::to_value(builtin_registry()).unwrap();
    let violations = check_recursion_registry_sound(&value);
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn registry_missing_builtin_fails_the_rule() {
    let mut registry = builtin_registry();
    registry.entries.retain(|e| e.kind != "refresh_closure");
    let value = serde_json::to_value(registry).unwrap();
    let violations = check_recursion_registry_sound(&value);
    assert!(violations.iter().any(|v| v.message.contains("refresh_closure")), "{violations:?}");
}

#[test]
fn malformed_registry_is_reported_not_panicked() {
    let violations = check_recursion_registry_sound(&json!({"schema": "atlas.action_registry/1"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}

// ---- instrument.state_sound / instrument.faces_sound ----

use super::{check_instrument_faces_sound, check_instrument_state_sound};
use atlas_recursion::{compute_instrument_state, InstrumentFaces, SCHEMA_INSTRUMENT_FACES};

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

#[test]
fn instrument_state_passes_the_rule() {
    let faces: InstrumentFaces = serde_json::from_value(instrument_faces_value()).unwrap();
    let value = serde_json::to_value(compute_instrument_state(&faces)).unwrap();
    let violations = check_instrument_state_sound(&value);
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn tampered_instrument_digest_fails() {
    let faces: InstrumentFaces = serde_json::from_value(instrument_faces_value()).unwrap();
    let mut state = compute_instrument_state(&faces);
    state.catalog_digest = "sha256:short".into();
    let value = serde_json::to_value(state).unwrap();
    let violations = check_instrument_state_sound(&value);
    assert!(violations.iter().any(|v| v.message.contains("catalog_digest")), "{violations:?}");
}

#[test]
fn null_catalog_faces_fails() {
    let mut value = instrument_faces_value();
    value["catalog"] = Value::Null;
    let violations = check_instrument_faces_sound(&value);
    assert!(violations.iter().any(|v| v.message.contains("catalog")), "{violations:?}");
}

#[test]
fn malformed_instrument_state_is_reported() {
    let violations = check_instrument_state_sound(&json!({"schema": "atlas.instrument_state/1"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}

// ---- recursion.instrument_invalidation_sound ----

use super::check_instrument_invalidation_sound;
use atlas_recursion::{invalidate_instrument, ArtifactDependency, InvalidationRequest};

fn invalidation_value() -> Value {
    let faces: InstrumentFaces = serde_json::from_value(instrument_faces_value()).unwrap();
    let before = compute_instrument_state(&faces);
    let mut after_faces = faces.clone();
    after_faces.rules.push("recursion.transition_sound".into());
    let after = compute_instrument_state(&after_faces);
    let request = InvalidationRequest {
        before,
        after,
        artifacts: vec![
            ArtifactDependency {
                id: "plan-cache".into(),
                kind: "plan".into(),
                requires: vec!["rule_digest".into()],
            },
            ArtifactDependency {
                id: "witness".into(),
                kind: "witness".into(),
                requires: vec!["formula_digest".into()],
            },
        ],
        provenance: "check-test".into(),
    };
    serde_json::to_value(invalidate_instrument(request).unwrap()).unwrap()
}

#[test]
fn invalidation_passes_the_rule() {
    let value = invalidation_value();
    let violations = check_instrument_invalidation_sound(&value);
    assert!(violations.is_empty(), "{violations:?}");
    assert_eq!(value["delta"], json!(["rule_digest"]));
    assert_eq!(value["invalidated"], json!(["plan-cache"]));
    assert_eq!(value["retained"], json!(["witness"]));
}

#[test]
fn tampered_invalidated_set_fails() {
    let mut value = invalidation_value();
    value["invalidated"] = json!([]);
    value["retained"] = json!(["plan-cache", "witness"]);
    let violations = check_instrument_invalidation_sound(&value);
    assert!(
        violations.iter().any(|v| v.message.contains("invalidated")),
        "{violations:?}"
    );
}

#[test]
fn tampered_delta_fails() {
    let mut value = invalidation_value();
    value["delta"] = json!([]);
    let violations = check_instrument_invalidation_sound(&value);
    assert!(
        violations.iter().any(|v| v.message.contains("delta")),
        "{violations:?}"
    );
}

#[test]
fn unknown_dependency_face_fails() {
    let mut value = invalidation_value();
    value["artifacts"][0]["requires"] = json!(["not_a_face"]);
    let violations = check_instrument_invalidation_sound(&value);
    assert!(
        violations.iter().any(|v| v.message.contains("未知仪器面")),
        "{violations:?}"
    );
}

#[test]
fn malformed_invalidation_is_reported() {
    let violations =
        check_instrument_invalidation_sound(&json!({"schema": "atlas.instrument_invalidation/1"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}

// ---- recursion.round_sound_2 ----

use super::check_recursion_round_sound_2;
use atlas_recursion::{next_round_2, RecursionRequest2, SCHEMA_RECURSION_REQUEST_2};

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

#[test]
fn cross_layer_report_passes_the_rule() {
    let violations = check_recursion_round_sound_2(&minimal_report2());
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn tampered_cross_layer_report_fails() {
    let mut value = minimal_report2();
    value["convergence"]["converged"] = json!(false);
    let violations = check_recursion_round_sound_2(&value);
    assert!(violations.iter().any(|v| v.message.contains("复算")), "{violations:?}");
}

#[test]
fn malformed_cross_layer_report_is_reported() {
    let violations = check_recursion_round_sound_2(&json!({"schema": "atlas.recursion_report/2"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}

fn improvement_verdict_value() -> Value {
    let request: atlas_recursion::GateProposalRequest = serde_json::from_value(json!({
        "proposal": {
            "schema": "atlas.improvement_proposal/1",
            "id": "imp1",
            "target": "kernel:recursion",
            "target_kind": "kernel",
            "claimed_effect": "faster fixpoint",
            "equivalence_risk": "may reorder actions",
            "evidence_requirements": ["equivalence.divergence"],
            "authority": "proposal",
            "provenance": "external:proposer#1"
        },
        "evidence": [{"requirement": "equivalence.divergence", "status": "satisfied", "reference": "session:artifacts/eq"}],
        "judge_false_accept": 0.02,
        "provenance": "recursion.gate_proposal#s1"
    }))
    .unwrap();
    serde_json::to_value(atlas_recursion::gate_proposal(request).unwrap()).unwrap()
}

#[test]
fn sound_improvement_verdict_passes() {
    assert!(super::check_improvement_verdict_sound(&improvement_verdict_value()).is_empty());
}

#[test]
fn tampered_improvement_verdict_value_fails() {
    let mut value = improvement_verdict_value();
    value["value"] = json!("rejected");
    let violations = super::check_improvement_verdict_sound(&value);
    assert!(violations.iter().any(|v| v.message.contains("复算")), "{violations:?}");
}

#[test]
fn improvement_verdict_claiming_execution_authority_fails() {
    let mut value = improvement_verdict_value();
    value["authority"] = json!("user_ratified");
    let violations = super::check_improvement_verdict_sound(&value);
    assert!(violations.iter().any(|v| v.message.contains("动作半环")), "{violations:?}");
}

#[test]
fn improvement_proposal_empty_requirements_fails() {
    let value = json!({
        "schema": "atlas.improvement_proposal/1",
        "id": "imp1", "target": "kernel", "target_kind": "kernel",
        "claimed_effect": "x", "equivalence_risk": "y",
        "evidence_requirements": [], "authority": "proposal", "provenance": "p"
    });
    let violations = super::check_improvement_proposal_sound(&value);
    assert!(violations.iter().any(|v| v.message.contains("evidence_requirements")), "{violations:?}");
}

// ---- recursion.gate_evidence_collection_sound ----

use super::check_gate_evidence_collection_sound;
use atlas_envelope::{
    assess_answerability, AnswerableEnvelope, AnswerableRequest, ContentRef, EvidenceSummary,
    Predicate, StatisticIdentity, StatisticRequirement, StatisticValue, TargetQuestion,
};
use atlas_foundry::{AxisTwin, AxisTwins, SCHEMA_FOUNDRY_AXIS_TWINS};
use atlas_recursion::{
    collect_gate_evidence, EvidenceSource, GateEvidenceRequest, ImprovementProposal,
    EVIDENCE_SATISFIED, IMPROVEMENT_AUTHORITY, SCHEMA_GATE_EVIDENCE_REQUEST,
    SCHEMA_IMPROVEMENT_PROPOSAL, SOURCE_ENVELOPE_ASSESS, SOURCE_FOUNDRY_AXIS_TWINS, TARGET_KERNEL,
};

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

fn twin_pair(axis: &str, realized: bool) -> AxisTwin {
    AxisTwin {
        axis: axis.into(),
        left_spec: format!("fictional_left_{axis}"),
        right_spec: format!("fictional_right_{axis}"),
        left_value: "rmsnorm".into(),
        right_value: "layernorm".into(),
        left_fingerprint: "sha256:left".into(),
        right_fingerprint: if realized {
            "sha256:right".into()
        } else {
            "sha256:left".into()
        },
        realized,
    }
}

/// 一份混合孪生报告：norm_kind 已实现、moe 未实现（诚实负结果）。
fn twins_report() -> AxisTwins {
    AxisTwins {
        schema: SCHEMA_FOUNDRY_AXIS_TWINS.into(),
        generator: "foundry_fictional.py".into(),
        generator_version: "1".into(),
        spec_digest: "sha256:specs".into(),
        axes: vec!["norm_kind".into(), "moe".into()],
        input_ids: vec![1, 2, 3, 4],
        pairs: vec![twin_pair("norm_kind", true), twin_pair("moe", false)],
    }
}

/// envelope.assess 的真实产物（由 owning crate 现算，内嵌请求）。
fn envelope_assessment_value() -> Value {
    let identity = StatisticIdentity {
        id: "nll".into(),
        quantity: "intervene.nll".into(),
        unit: Some("nll".into()),
        estimator: Some("readout".into()),
        scope: None,
        pathway: None,
        condition: None,
        model: None,
    };
    let request = AnswerableRequest {
        schema: atlas_envelope::schema::SCHEMA_ANSWERABLE_REQUEST.into(),
        id: "request.nll".into(),
        envelope: AnswerableEnvelope {
            schema: atlas_envelope::schema::SCHEMA_ANSWERABLE_ENVELOPE.into(),
            id: "scope.nll".into(),
            problem_family: "nll".into(),
            target_question: TargetQuestion {
                id: "q".into(),
                statement: "is the declared nll reading measured?".into(),
            },
            requirements: vec![StatisticRequirement {
                id: "req_nll".into(),
                role: "measurement".into(),
                required: true,
                identity: identity.clone(),
                accepted_statuses: vec!["ok".into()],
                min_precision: None,
                truncation: None,
            }],
            assumptions: vec![],
            predicate: Predicate::Has {
                statistic: "nll".into(),
            },
            invalidation: vec![],
        },
        evidence: EvidenceSummary {
            schema: atlas_envelope::schema::SCHEMA_EVIDENCE_SUMMARY.into(),
            id: "evidence.nll".into(),
            model: ContentRef {
                kind: "weights_sha256".into(),
                value: "aaaa".into(),
            },
            statistics: vec![StatisticValue {
                identity,
                status: "ok".into(),
                value: Some(4.5),
                uncertainty: None,
                truncation: None,
                evidence: None,
            }],
        },
    };
    serde_json::to_value(assess_answerability(&request).expect("夹具请求应能判定")).unwrap()
}

fn gate_evidence_value() -> Value {
    let artifact = serde_json::to_value(twins_report()).unwrap();
    let request = GateEvidenceRequest {
        schema: SCHEMA_GATE_EVIDENCE_REQUEST.into(),
        proposal: evidence_proposal(&["axis.norm_kind", "axis.moe", "envelope"]),
        sources: vec![
            EvidenceSource {
                requirement: "axis.norm_kind".into(),
                kind: SOURCE_FOUNDRY_AXIS_TWINS.into(),
                reference: "artifact:twins.1".into(),
                axis: Some("norm_kind".into()),
                artifact: artifact.clone(),
            },
            EvidenceSource {
                requirement: "axis.moe".into(),
                kind: SOURCE_FOUNDRY_AXIS_TWINS.into(),
                reference: "artifact:twins.1".into(),
                axis: Some("moe".into()),
                artifact,
            },
            EvidenceSource {
                requirement: "envelope".into(),
                kind: SOURCE_ENVELOPE_ASSESS.into(),
                reference: "artifact:assess.1".into(),
                axis: None,
                artifact: envelope_assessment_value(),
            },
        ],
        provenance: "test:check".into(),
    };
    serde_json::to_value(collect_gate_evidence(request).expect("收集应当成功")).unwrap()
}

#[test]
fn sound_gate_evidence_collection_passes() {
    let value = gate_evidence_value();
    let violations = check_gate_evidence_collection_sound(&value);
    assert!(violations.is_empty(), "{violations:?}");
    assert_eq!(value["counts"]["requirements"], json!(3));
    assert_eq!(value["counts"]["satisfied"], json!(2));
    assert_eq!(value["counts"]["refuted"], json!(1));
    assert_eq!(value["counts"]["missing"], json!(0));
    assert_eq!(value["verdict_preview"], json!("rejected"));
    assert_eq!(value["authority"], json!("proposal"));
}

#[test]
fn tampered_gate_evidence_status_fails() {
    let mut value = gate_evidence_value();
    value["evidence"][1]["status"] = json!("satisfied");
    let violations = check_gate_evidence_collection_sound(&value);
    assert!(
        violations
            .iter()
            .any(|v| v.message.contains("evidence[1].status")),
        "{violations:?}"
    );
}

#[test]
fn tampered_gate_evidence_counts_fail() {
    let mut value = gate_evidence_value();
    value["counts"]["satisfied"] = json!(3);
    let violations = check_gate_evidence_collection_sound(&value);
    assert!(
        violations
            .iter()
            .any(|v| v.message.contains("counts.satisfied")),
        "{violations:?}"
    );
}

#[test]
fn tampered_gate_evidence_preview_fails() {
    let mut value = gate_evidence_value();
    value["verdict_preview"] = json!("accepted_for_review");
    let violations = check_gate_evidence_collection_sound(&value);
    assert!(
        violations
            .iter()
            .any(|v| v.message.contains("verdict_preview")),
        "{violations:?}"
    );
}

#[test]
fn tampered_upstream_artifact_inside_the_request_fails() {
    let mut value = gate_evidence_value();
    // 只改内嵌上游产物的指纹：norm_kind 立刻变成未实现，记录的 satisfied 对不上。
    value["request"]["sources"][0]["artifact"]["pairs"][0]["right_fingerprint"] =
        json!("sha256:left");
    let violations = check_gate_evidence_collection_sound(&value);
    assert!(
        violations
            .iter()
            .any(|v| v.message.contains("evidence[0].status")),
        "{violations:?}"
    );
}

#[test]
fn escalated_gate_evidence_authority_fails() {
    let mut value = gate_evidence_value();
    value["authority"] = json!("user_ratified");
    let violations = check_gate_evidence_collection_sound(&value);
    assert!(
        violations.iter().any(|v| v.message.contains("authority")),
        "{violations:?}"
    );
}

#[test]
fn malformed_gate_evidence_collection_is_reported() {
    let violations = check_gate_evidence_collection_sound(
        &json!({"schema": "atlas.gate_evidence_collection/1"}),
    );
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}

// ---- recursion.kernel_improvement_plan_sound ----

use super::check_kernel_improvement_plan_sound;
use atlas_recursion::{
    improve_kernel, KernelImproveRequest, Ratification, StageEvidence,
    SCHEMA_KERNEL_IMPROVE_REQUEST, STAGE_CALIBRATION, STAGE_DIVERGENCE, STAGE_GATE,
    STAGE_INVALIDATION, STAGE_REVALIDATION,
};

fn ratification() -> Ratification {
    Ratification {
        approved: true,
        adjudicator: "user".into(),
        code_version: "v2".into(),
        reference: "record:ratification.1".into(),
    }
}

fn kernel_plan_value_with(record: Option<Ratification>) -> Value {
    let faces: InstrumentFaces = serde_json::from_value(instrument_faces_value()).unwrap();
    let stage = |name: &str| StageEvidence {
        stage: name.into(),
        status: EVIDENCE_SATISFIED.into(),
        reference: format!("artifact:{name}.1"),
    };
    let request = KernelImproveRequest {
        schema: SCHEMA_KERNEL_IMPROVE_REQUEST.into(),
        proposal: evidence_proposal(&["divergence", "calibration"]),
        instrument: compute_instrument_state(&faces),
        evidence: vec![
            stage(STAGE_DIVERGENCE),
            stage(STAGE_CALIBRATION),
            stage(STAGE_GATE),
            stage(STAGE_INVALIDATION),
            stage(STAGE_REVALIDATION),
        ],
        ratification: record,
        provenance: "test:check".into(),
    };
    serde_json::to_value(improve_kernel(request).expect("编排应当成功")).unwrap()
}

fn kernel_plan_value() -> Value {
    kernel_plan_value_with(Some(ratification()))
}

#[test]
fn sound_kernel_improvement_plan_passes() {
    let value = kernel_plan_value();
    let violations = check_kernel_improvement_plan_sound(&value);
    assert!(violations.is_empty(), "{violations:?}");
    assert_eq!(value["complete"], json!(true));
    assert_eq!(value["next_stage"], json!(""));
}

#[test]
fn kernel_plan_without_ratification_stops_at_the_action_boundary() {
    let value = kernel_plan_value_with(None);
    let violations = check_kernel_improvement_plan_sound(&value);
    assert!(violations.is_empty(), "{violations:?}");
    assert_eq!(value["complete"], json!(false));
    assert_eq!(value["next_stage"], json!("ratification"));
    assert_eq!(value["stages"][5]["status"], json!("blocked"));
}

#[test]
fn tampered_kernel_plan_stage_fails() {
    let mut value = kernel_plan_value();
    value["stages"][1]["status"] = json!("missing");
    let violations = check_kernel_improvement_plan_sound(&value);
    assert!(
        violations.iter().any(|v| v.message.contains("stages")),
        "{violations:?}"
    );
}

#[test]
fn tampered_kernel_plan_next_stage_fails() {
    let mut value = kernel_plan_value_with(None);
    value["next_stage"] = json!("gate");
    let violations = check_kernel_improvement_plan_sound(&value);
    assert!(
        violations.iter().any(|v| v.message.contains("next_stage")),
        "{violations:?}"
    );
}

#[test]
fn flipped_kernel_plan_complete_fails() {
    let mut value = kernel_plan_value_with(None);
    value["complete"] = json!(true);
    let violations = check_kernel_improvement_plan_sound(&value);
    assert!(
        violations.iter().any(|v| v.message.contains("complete")),
        "{violations:?}"
    );
}

#[test]
fn escalated_kernel_plan_authority_fails() {
    let mut value = kernel_plan_value();
    value["authority"] = json!("user_ratified");
    let violations = check_kernel_improvement_plan_sound(&value);
    assert!(
        violations.iter().any(|v| v.message.contains("authority")),
        "{violations:?}"
    );
}

#[test]
fn hidden_kernel_plan_action_boundary_fails() {
    let mut value = kernel_plan_value();
    value["action_boundary"] = json!([]);
    let violations = check_kernel_improvement_plan_sound(&value);
    assert!(
        violations
            .iter()
            .any(|v| v.message.contains("action_boundary")),
        "{violations:?}"
    );
}

#[test]
fn malformed_kernel_improvement_plan_is_reported() {
    let violations =
        check_kernel_improvement_plan_sound(&json!({"schema": "atlas.kernel_improvement_plan/1"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}

// ---------------------------------------------------------------------------
// /2 跨层转移与链（transition_sound_2 / chain_sound_2）
// ---------------------------------------------------------------------------

fn minimal_transition2() -> atlas_recursion::StateTransition2 {
    let report: atlas_recursion::RecursionReport2 =
        serde_json::from_value(minimal_report2()).unwrap();
    let prior = report.request.clone();
    atlas_recursion::StateTransition2 {
        schema: atlas_recursion::SCHEMA_STATE_TRANSITION_2.into(),
        id: prior.id.clone(),
        round: prior.round + 1,
        prior: prior.clone(),
        actions: report.actions.clone(),
        receipts: vec![],
        next: atlas_recursion::apply_transition_2(
            &prior,
            &report.actions,
            &[],
            &report.report_digest,
        ),
        prior_report_digest: report.report_digest.clone(),
        report: Some(report),
    }
}

#[test]
fn cross_layer_transition_replay_passes_the_rule() {
    let value = serde_json::to_value(minimal_transition2()).unwrap();
    let violations = check_recursion_transition_sound_2(&value);
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn hand_injected_action_fails_the_transition_sound_2_rule() {
    let mut transition = minimal_transition2();
    transition.actions.push(atlas_recursion::RecursionAction {
        kind: "cast_spec".into(),
        subject: "spec:smuggled".into(),
        reason: "手注入".into(),
        remedy: "remedy".into(),
        expected_gain: 0.0,
    });
    let value = serde_json::to_value(&transition).unwrap();
    let violations = check_recursion_transition_sound_2(&value);
    assert!(
        violations.iter().any(|v| v.message.contains("不能手注入或篡改")),
        "{violations:?}"
    );
}

#[test]
fn done_receipt_without_payload_fails_the_transition_sound_2_rule() {
    let mut transition = minimal_transition2();
    transition.receipts.push(atlas_recursion::ActionReceipt2 {
        kind: "crystallize_law".into(),
        subject: "law:ghost".into(),
        status: atlas_recursion::RECEIPT_DONE.into(),
        result_ref: "session:s1".into(),
        payload: None,
        reason: None,
    });
    let value = serde_json::to_value(&transition).unwrap();
    let violations = check_recursion_transition_sound_2(&value);
    assert!(
        violations
            .iter()
            .any(|v| v.message.contains("必须携带类型化产物"))
            && violations.iter().any(|v| v.message.contains("孤儿回执")),
        "{violations:?}"
    );
}

#[test]
fn malformed_transition2_is_reported() {
    let violations =
        check_recursion_transition_sound_2(&json!({"schema": "atlas.state_transition/2"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}

fn minimal_chain2() -> atlas_recursion::RecursionChain2 {
    let report: atlas_recursion::RecursionReport2 =
        serde_json::from_value(minimal_report2()).unwrap();
    atlas_recursion::RecursionChain2 {
        schema: atlas_recursion::SCHEMA_FOUNDRY_CHAIN_2.into(),
        generator: "atlas-check tests".into(),
        generator_version: "1".into(),
        counts: atlas_recursion::ChainCounts {
            rounds: 1,
            converged: report.convergence.converged as u64,
        },
        chain_linked: true,
        rounds: vec![atlas_recursion::ChainRound2 {
            round: 1,
            request: "r1.json".into(),
            report_ref: "report1.json".into(),
            request_digest: report.request_digest.clone(),
            report_digest: report.report_digest.clone(),
            next_state_digest: report.next_state_digest.clone(),
            gaps: report.gaps.iter().map(|gap| gap.kind.clone()).collect(),
            actions: report.actions.len() as u64,
            converged: report.convergence.converged,
            report: Some(report),
        }],
    }
}

#[test]
fn cross_layer_chain_replay_passes_the_rule() {
    let value = serde_json::to_value(minimal_chain2()).unwrap();
    let violations = check_recursion_chain_sound_2(&value);
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn tampered_chain_digest_fails_the_chain_sound_2_rule() {
    let mut chain = minimal_chain2();
    chain.rounds[0].report_digest = format!("sha256:{}", "f".repeat(64));
    let value = serde_json::to_value(&chain).unwrap();
    let violations = check_recursion_chain_sound_2(&value);
    assert!(
        violations.iter().any(|v| v.message.contains("不一致")),
        "{violations:?}"
    );
}

#[test]
fn malformed_chain2_is_reported() {
    let violations =
        check_recursion_chain_sound_2(&json!({"schema": "atlas.foundry_recursion_chain/2"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}
