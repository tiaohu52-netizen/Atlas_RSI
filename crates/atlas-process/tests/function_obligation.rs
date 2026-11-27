//! Function candidate aggregation and obligation ledger tests.

use std::collections::BTreeMap;

use atlas_core::identity::ValueIdentity;
use atlas_core::{OpenName, Scope, Unit};
use atlas_process::{
    function_candidates, ledger_errors, obligation_dependency_graph, obligation_gaps,
    obligation_status, report_errors, ExplanationObligation, FunctionCandidatesRequest,
    FunctionGrouping, InterventionEvidence, ObligationLedger, RequiredEvidence, UnitResponse,
    UnitResult, SCHEMA_EXPLANATION_OBLIGATION, SCHEMA_FUNCTION_CANDIDATES_REQUEST,
    SCHEMA_OBLIGATION_LEDGER, SCHEMA_UNIT_RESULT,
};
use serde_json::Map;

fn unit_result(id: &str, region: &str, domain: &str, value: f64) -> UnitResult {
    UnitResult {
        schema: SCHEMA_UNIT_RESULT.into(),
        unit_id: id.into(),
        status: "ok".into(),
        identity: ValueIdentity {
            quantity: Some("nll".into()),
            pathway: "function".into(),
            scope: Scope::NotApplicable,
            unit: Unit::from_name("nat/token"),
            estimator: "mean".into(),
            model: None,
            corpus: None,
            condition: Some(domain.into()),
            variable: None,
            task: None,
            frame: None,
        },
        region: vec![region.into()],
        history_window: None,
        response: Some(UnitResponse {
            value,
            reference: 0.0,
            uncertainty: None,
            provenance: Map::new(),
        }),
        missing_signals: Vec::new(),
        missing_baseline: Vec::new(),
        bypass_unresolved: false,
        reason: None,
        provenance: Map::new(),
    }
}

fn function_request(grouping: &str, min_units: u32, results: Vec<UnitResult>) -> FunctionCandidatesRequest {
    FunctionCandidatesRequest {
        schema: SCHEMA_FUNCTION_CANDIDATES_REQUEST.into(),
        unit_results: results,
        intervention_evidence: vec![InterventionEvidence {
            unit_id: "u1".into(),
            reference: "work/fork_a.json".into(),
            effect: Some(1.0),
            direction: Some("positive".into()),
        }],
        grouping: FunctionGrouping {
            by: grouping.into(),
            min_units,
        },
    }
}

#[test]
fn function_candidates_group_by_response_direction() {
    let request = function_request(
        "response_direction",
        2,
        vec![
            unit_result("u1", "p1", "ctx", 1.0),
            unit_result("u2", "p2", "ctx", 2.0),
            unit_result("u3", "p3", "ctx", -1.0),
        ],
    );
    let result = function_candidates(&request);
    assert_eq!(result.status, "ok");
    assert_eq!(result.candidates.len(), 1);
    let candidate = &result.candidates[0];
    assert_eq!(candidate.response_profile.unit_ids, vec!["u1", "u2"]);
    assert_eq!(
        candidate.response_profile.shared_response_direction.as_deref(),
        Some("positive")
    );
    assert_eq!(candidate.status, "open");
    assert_eq!(candidate.response_profile.intervention_evidence, vec!["work/fork_a.json"]);
}

#[test]
fn function_candidates_keep_excluded_units_explicit() {
    let mut failed = unit_result("u3", "p3", "ctx", -1.0);
    failed.status = "partial".into();
    failed.reason = Some("missing baseline".into());
    let request = function_request(
        "response_direction",
        2,
        vec![
            unit_result("u1", "p1", "ctx", 1.0),
            unit_result("u2", "p2", "ctx", 2.0),
            failed,
        ],
    );
    let result = function_candidates(&request);
    assert_eq!(result.status, "partial");
    assert_eq!(result.candidates.len(), 1);
    assert_eq!(result.unexplained.len(), 1);
    assert!(result.unexplained[0].contains("u3"));
}

#[test]
fn function_candidates_group_by_input_domain_and_overlap() {
    let domain = function_request(
        "input_domain",
        2,
        vec![
            unit_result("u1", "p1", "ctx-a", 1.0),
            unit_result("u2", "p2", "ctx-a", 2.0),
            unit_result("u3", "p3", "ctx-b", 3.0),
        ],
    );
    let result = function_candidates(&domain);
    assert_eq!(result.status, "ok");
    assert_eq!(result.candidates.len(), 1);
    assert_eq!(
        result.candidates[0].response_profile.input_domain_coverage.as_deref(),
        Some("ctx-a")
    );

    let overlap = function_request(
        "region_overlap",
        2,
        vec![
            unit_result("u1", "p1", "ctx", 1.0),
            unit_result("u2", "p1", "ctx", 2.0),
            unit_result("u3", "p3", "ctx", 3.0),
        ],
    );
    let result = function_candidates(&overlap);
    assert_eq!(result.status, "ok");
    assert_eq!(result.candidates.len(), 1);
    assert_eq!(result.candidates[0].response_profile.unit_ids, vec!["u1", "u2"]);
}

#[test]
fn function_candidates_preserve_unknown_grouping_and_invalid_requests() {
    let unknown = function_request("spectral_cluster", 2, vec![unit_result("u1", "p1", "ctx", 1.0)]);
    let result = function_candidates(&unknown);
    assert_eq!(result.status, "error");
    assert!(result.reason.unwrap().contains("spectral_cluster"));

    let zero = function_request("response_direction", 0, vec![unit_result("u1", "p1", "ctx", 1.0)]);
    let result = function_candidates(&zero);
    assert_eq!(result.status, "error");

    let duplicate = function_request(
        "response_direction",
        2,
        vec![
            unit_result("u1", "p1", "ctx", 1.0),
            unit_result("u1", "p2", "ctx", 2.0),
        ],
    );
    let result = function_candidates(&duplicate);
    assert_eq!(result.status, "error");
}

#[test]
fn function_candidates_report_empty_groups_honestly() {
    let request = function_request(
        "response_direction",
        3,
        vec![
            unit_result("u1", "p1", "ctx", 1.0),
            unit_result("u2", "p2", "ctx", 2.0),
        ],
    );
    let result = function_candidates(&request);
    assert_eq!(result.status, "partial");
    assert!(result.candidates.is_empty());
    assert!(result.reason.unwrap().contains("min_units"));
}

fn obligation(id: &str, status: &str) -> ExplanationObligation {
    ExplanationObligation {
        schema: SCHEMA_EXPLANATION_OBLIGATION.into(),
        id: id.into(),
        subject_id: "candidate:1".into(),
        proposition_kind: OpenName::new("response_relation"),
        owner: "test".into(),
        candidate_digest: "sha256:abc".into(),
        required_evidence: RequiredEvidence {
            observation_kinds: vec![OpenName::new("intervene.nll")],
            comparison_relations: vec!["equal_within_tolerance".into()],
            counterfactual_required: true,
            negative_cases_required: false,
            independent_verifier_required: true,
        },
        evidence_bindings: BTreeMap::new(),
        verifier_refs: Vec::new(),
        dependency_obligation_refs: Vec::new(),
        counterexample_refs: Vec::new(),
        unavailable_authority: Vec::new(),
        unresolved: Vec::new(),
        status: status.into(),
        unlock_condition: None,
        provenance: Map::new(),
    }
}

fn bind_all(mut item: ExplanationObligation) -> ExplanationObligation {
    item.evidence_bindings
        .insert("intervene.nll".into(), vec!["work/nll.json".into()]);
    item.evidence_bindings.insert(
        "equal_within_tolerance".into(),
        vec!["work/compare.json".into()],
    );
    item.evidence_bindings
        .insert("counterfactual".into(), vec!["work/fork.json".into()]);
    item.verifier_refs.push("work/verifier.json".into());
    item
}

fn ledger(obligations: Vec<ExplanationObligation>) -> ObligationLedger {
    ObligationLedger {
        schema: SCHEMA_OBLIGATION_LEDGER.into(),
        obligations,
    }
}

#[test]
fn obligation_locally_closed_requires_every_binding() {
    let mut item = obligation("o1", "locally_closed");
    let report = obligation_status(&ledger(vec![item.clone()]), "candidate:1");
    assert_eq!(report.status, "ok");
    assert_eq!(report.obligations[0].effective_status, "open");
    assert!(!report.gaps.is_empty());

    item = bind_all(item);
    let report = obligation_status(&ledger(vec![item]), "candidate:1");
    assert_eq!(report.obligations[0].effective_status, "locally_closed");
    assert!(report.gaps.is_empty());
}

#[test]
fn obligation_unresolved_and_authority_block_closure() {
    let mut item = bind_all(obligation("o1", "locally_closed"));
    item.unresolved.push("missing negative case".into());
    let report = obligation_status(&ledger(vec![item.clone()]), "candidate:1");
    assert_eq!(report.obligations[0].effective_status, "open");
    assert!(report.gaps[0].unresolved[0].contains("negative"));

    item.unresolved.clear();
    item.unavailable_authority.push("verifier offline".into());
    let report = obligation_status(&ledger(vec![item]), "candidate:1");
    assert_eq!(report.obligations[0].effective_status, "open");
    assert!(report.gaps[0].unavailable_authority[0].contains("offline"));
}

#[test]
fn obligation_contradicted_requires_a_counterexample() {
    let mut item = obligation("o1", "contradicted");
    let report = obligation_status(&ledger(vec![item.clone()]), "candidate:1");
    assert_eq!(report.obligations[0].effective_status, "open");

    item.counterexample_refs.push("work/negative.json".into());
    let report = obligation_status(&ledger(vec![item]), "candidate:1");
    assert_eq!(report.obligations[0].effective_status, "contradicted");
}

#[test]
fn obligation_dependencies_must_close_first() {
    let mut parent = bind_all(obligation("parent", "locally_closed"));
    parent.dependency_obligation_refs = vec!["child".into()];
    let child = bind_all(obligation("child", "locally_closed"));
    let report = obligation_status(&ledger(vec![parent.clone(), child.clone()]), "candidate:1");
    let parent_view = report
        .obligations
        .iter()
        .find(|view| view.id == "parent")
        .unwrap();
    assert_eq!(parent_view.effective_status, "locally_closed");

    let open_child = obligation("child", "open");
    let report = obligation_status(&ledger(vec![parent, open_child]), "candidate:1");
    let parent_view = report
        .obligations
        .iter()
        .find(|view| view.id == "parent")
        .unwrap();
    assert_eq!(parent_view.effective_status, "open");
    assert!(parent_view
        .missing_evidence
        .iter()
        .any(|gap| gap.contains("child")));
}

#[test]
fn obligation_ledger_flags_cycles_and_graph_reports_them() {
    let a = obligate_cycle("a", "b");
    let b = obligate_cycle("b", "a");
    let errors = ledger_errors(&ledger(vec![a.clone(), b]));
    assert!(errors.iter().any(|error| error.contains('环')));

    let report = obligation_dependency_graph(&ledger(vec![a, obligate_cycle("b", "a")]));
    assert_eq!(report.status, "undetermined");
    let graph = report.graph.unwrap();
    assert!(!graph.cycles.is_empty());
    assert!(graph.roots.is_empty());
}

fn obligate_cycle(id: &str, dep: &str) -> ExplanationObligation {
    let mut item = bind_all(obligation(id, "locally_closed"));
    item.dependency_obligation_refs = vec![dep.into()];
    item
}

#[test]
fn obligation_gaps_and_missing_subject_are_explicit() {
    let report = obligation_gaps(&ledger(vec![obligation("o1", "open")]));
    assert_eq!(report.status, "ok");
    assert_eq!(report.gaps.len(), 1);
    assert_eq!(report.gaps[0].obligation_id, "o1");

    let report = obligation_status(&ledger(vec![obligation("o1", "open")]), "other");
    assert_eq!(report.status, "undetermined");
    assert!(report.reason.unwrap().contains("other"));
}

#[test]
fn obligation_report_checks_graph_status_consistency() {
    let mut item = obligate_cycle("a", "b");
    item.dependency_obligation_refs = vec!["b".into()];
    let report = obligation_dependency_graph(&ledger(vec![item, obligate_cycle("b", "a")]));
    let mut broken = report.clone();
    broken.status = "ok".into();
    broken.reason = None;
    assert!(report_errors(&broken).iter().any(|error| error.contains('环')));
    assert!(report_errors(&report).is_empty());
}

#[test]
fn obligation_state_machine_open_narrowed_closed() {
    let mut open = obligation("o1", "open");
    open.unresolved = vec!["missing negative case".into()];
    let report = obligation_status(&ledger(vec![open]), "candidate:1");
    assert_eq!(report.obligations[0].effective_status, "open");

    let mut narrowed = bind_all(obligation("o1", "narrowed"));
    narrowed
        .evidence_bindings
        .remove("counterfactual");
    let report = obligation_status(&ledger(vec![narrowed]), "candidate:1");
    assert_eq!(report.obligations[0].effective_status, "narrowed");

    let closed = bind_all(obligation("o1", "locally_closed"));
    let report = obligation_status(&ledger(vec![closed]), "candidate:1");
    assert_eq!(report.obligations[0].effective_status, "locally_closed");
}
