//! Function candidate and obligation contract rules.

use super::*;

fn candidate(status: &str) -> Value {
    json!({
        "schema": "atlas.function_candidate/1",
        "id": "fc1",
        "kind": "response_profile",
        "response_profile": {"unit_ids": ["u1", "u2"]},
        "unexplained": [],
        "status": status,
        "provenance": {}
    })
}

fn candidates_result(status: &str, candidates: Vec<Value>) -> Value {
    json!({
        "schema": "atlas.function_candidates_result/1",
        "status": status,
        "candidates": candidates,
        "unexplained": [],
        "provenance": {}
    })
}

#[test]
fn function_candidates_legal_result_is_quiet() {
    let report = check_artifact(
        "function_candidates_result",
        &candidates_result("ok", vec![candidate("open")]),
    );
    assert!(entry_of(&report, "process.function_candidates_consistent").ok);
}

#[test]
fn function_candidates_ok_requires_a_candidate() {
    let report = check_artifact(
        "function_candidates_result",
        &candidates_result("ok", Vec::new()),
    );
    assert_rule_fired(&report, "process.function_candidates_consistent");
}

#[test]
fn function_candidate_narrowed_requires_a_boundary() {
    let report = check_artifact("function_candidate", &candidate("narrowed"));
    assert_rule_fired(&report, "process.function_candidate_consistent");
}

fn obligation(status: &str) -> Value {
    json!({
        "schema": "atlas.explanation_obligation/1",
        "id": "o1",
        "subject_id": "candidate:1",
        "proposition_kind": "response_relation",
        "owner": "test",
        "candidate_digest": "sha256:abc",
        "required_evidence": {
            "observation_kinds": ["intervene.nll"],
            "comparison_relations": ["equal_within_tolerance"],
            "counterfactual_required": true,
            "negative_cases_required": false,
            "independent_verifier_required": true
        },
        "evidence_bindings": {},
        "verifier_refs": [],
        "dependency_obligation_refs": [],
        "counterexample_refs": [],
        "unavailable_authority": [],
        "unresolved": [],
        "status": status,
        "provenance": {}
    })
}

#[test]
fn obligation_open_may_keep_missing_evidence() {
    let report = check_artifact("explanation_obligation", &obligation("open"));
    assert!(entry_of(&report, "process.explanation_obligation_consistent").ok);
}

#[test]
fn obligation_locally_closed_requires_bindings() {
    let report = check_artifact("explanation_obligation", &obligation("locally_closed"));
    assert_rule_fired(&report, "process.explanation_obligation_consistent");
}

#[test]
fn obligation_ledger_flags_cycles() {
    let mut a = obligation("locally_closed");
    a["id"] = json!("a");
    a["dependency_obligation_refs"] = json!(["b"]);
    let mut b = obligation("locally_closed");
    b["id"] = json!("b");
    b["dependency_obligation_refs"] = json!(["a"]);
    let ledger = json!({
        "schema": "atlas.obligation_ledger/1",
        "obligations": [a, b]
    });
    let report = check_artifact("obligation_ledger", &ledger);
    assert_rule_fired(&report, "process.obligation_ledger_consistent");
}

#[test]
fn obligation_report_flags_cycle_as_ok() {
    let report = json!({
        "schema": "atlas.obligation_report/1",
        "query": "dependency_graph",
        "status": "ok",
        "graph": {
            "nodes": [{"id": "a", "subject_id": "s", "status": "open"}],
            "edges": [{"from": "a", "to": "a"}],
            "roots": [],
            "cycles": [["a", "a"]]
        },
        "provenance": {}
    });
    let checked = check_artifact("obligation_report", &report);
    assert_rule_fired(&checked, "process.obligation_report_consistent");
}

fn trajectory_json() -> Value {
    json!({
        "schema": "atlas.unit_trajectory/1",
        "status": "ok",
        "series": [{
            "unit_id": "u1",
            "status": "ok",
            "points": [{"at": "ckpt-1", "status": "ok", "value": 1.0}],
            "gaps": []
        }],
        "gaps": [],
        "provenance": {}
    })
}

#[test]
fn unit_trajectory_legal_result_is_quiet() {
    let report = check_artifact("unit_trajectory", &trajectory_json());
    assert!(entry_of(&report, "process.unit_trajectory_consistent").ok);
}

#[test]
fn unit_trajectory_rejects_total_score_and_non_ok_value() {
    let mut total = trajectory_json();
    total["total"] = json!(0.5);
    let report = check_artifact("unit_trajectory", &total);
    assert_rule_fired(&report, "process.unit_trajectory_consistent");

    let mut non_ok = trajectory_json();
    non_ok["series"][0]["status"] = json!("partial");
    non_ok["series"][0]["points"][0] = json!({
        "at": "ckpt-1", "status": "partial", "value": 1.0, "reason": "missing"
    });
    non_ok["series"][0]["gaps"] = json!(["u1 @ ckpt-1"]);
    non_ok["status"] = json!("partial");
    non_ok["reason"] = json!("one point missing");
    let report = check_artifact("unit_trajectory", &non_ok);
    assert_rule_fired(&report, "process.unit_trajectory_consistent");
}
