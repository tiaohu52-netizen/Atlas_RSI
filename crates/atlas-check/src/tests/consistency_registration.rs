//! 十个「已注册但此前没有触发测试」的一致性规则：坏产物必须让对应规则 id 出现在报告里。
//!
//! `unit_contracts.rs` / `function_obligation.rs` 已钉住另外 8 条 process 规则；
//! 这里补齐 unit_result、四条 space 几何、两条 assembly、三条 session，
//! 并对全部 18 条做「注册即接线」断言（id 在 lint 表里、kind 与产物种类一致）。
//! 规则 id 与 `function_obligation.rs` 同样写成字面量：这些常量在各子模块里，
//! `rules/mod.rs` 没有把它们再导出给测试模块，字面量反而钉得最死。
//! 测试全部离线、确定性：坏产物用最小 JSON 手写，只坏一处。

use super::*;

/// 18 条规则必须都在 lint 表里注册，且 kind 与所属产物种类一致。
/// kind 字符串来源：各产物 crate 自己的 `SCHEMA_KINDS`
/// （atlas-process/src/schema.rs、atlas-space/src/schema.rs、
/// atlas-session/src/schema.rs、atlas-assembly-contract/src/schema.rs）。
#[test]
fn consistency_rules_are_registered_as_lint_with_their_artifact_kind() {
    let expected: [(&str, &str); 18] = [
        ("assembly.composition_definition_consistent", "component_definition"),
        ("assembly.capability_graph_consistent", "capability_graph"),
        ("space.intervention_geometry_consistency", "intervention_geometry"),
        ("space.intervention_plan_consistency", "intervention_plan"),
        ("space.region_unit_consistent", "region_unit"),
        ("space.mechanism_candidate_consistent", "mechanism_candidate"),
        ("process.function_candidates_consistent", "function_candidates_result"),
        ("process.function_candidate_consistent", "function_candidate"),
        ("process.explanation_obligation_consistent", "explanation_obligation"),
        ("process.obligation_ledger_consistent", "obligation_ledger"),
        ("process.obligation_report_consistent", "obligation_report"),
        ("process.unit_result_consistent", "unit_result"),
        ("process.unit_transport_consistent", "unit_transport"),
        ("process.unit_composition_consistent", "unit_composition"),
        ("process.unit_trajectory_consistent", "unit_trajectory"),
        ("session.model_view_consistent", "model_view"),
        ("session.entries_consistent", "session"),
        ("session.revalidation_consistent", "session_revalidation"),
    ];
    for (id, kind) in expected {
        let rule = rule_by_id(id).unwrap_or_else(|| panic!("规则 {id} 没有注册进规则表"));
        assert_eq!(rule.kind, kind, "规则 {id} 的 kind 必须是产物种类 {kind}");
        assert!(
            lint_rules().iter().any(|r| r.id == id),
            "规则 {id} 不在 lint 表里（一致性规则属于语义 lint 层）"
        );
        assert!(
            !infer_rules().iter().any(|r| r.id == id),
            "规则 {id} 不该出现在产物反推表里"
        );
        // 引擎按 kind 过滤后必须真的带上这条规则，否则 `atlas check --kind` 跑不到它。
        assert!(
            rules_for_kind(kind).iter().any(|r| r.id == id),
            "kind `{kind}` 的规则表里没有 {id}"
        );
    }
}

// ---- unit_result：process.unit_result_consistent ----

fn unit_result_json() -> Value {
    json!({
        "schema": "atlas.unit_result/1",
        "unit_id": "u1",
        "status": "ok",
        "identity": {"quantity": "nll_delta", "unit": "nll", "estimator": "mean"},
        "region": ["e1"],
        "response": {"value": 0.1, "reference": 0.2}
    })
}

#[test]
fn unit_result_legal_result_is_quiet() {
    let report = check_artifact("unit_result", &unit_result_json());
    assert!(entry_of(&report, "process.unit_result_consistent").ok);
}

#[test]
fn unit_result_ok_without_response_is_flagged() {
    let mut value = unit_result_json();
    value.as_object_mut().unwrap().remove("response");
    let report = check_artifact("unit_result", &value);
    assert_rule_fired(&report, "process.unit_result_consistent");
    assert_others_quiet(&report, "process.unit_result_consistent");
}

// ---- space 几何四条：intervention_geometry / intervention_plan / region_unit / mechanism_candidate ----

fn geometry_json() -> Value {
    json!({
        "schema": "atlas.intervention_geometry/1",
        "model": "bonsai2",
        "layers": [{
            "index": 0,
            "path": "model.layers.0",
            "attention": {
                "module": "model.layers.0.attn",
                "n_heads": 2,
                "head_dim": 4,
                "output_width": 8
            }
        }]
    })
}

#[test]
fn intervention_geometry_legal_result_is_quiet() {
    let report = check_artifact("intervention_geometry", &geometry_json());
    assert!(entry_of(&report, "space.intervention_geometry_consistency").ok);
}

#[test]
fn intervention_geometry_head_width_mismatch_is_flagged() {
    let mut value = geometry_json();
    value["layers"][0]["attention"]["n_heads"] = json!(3);
    let report = check_artifact("intervention_geometry", &value);
    assert_rule_fired(&report, "space.intervention_geometry_consistency");
    assert_others_quiet(&report, "space.intervention_geometry_consistency");
}

fn plan_json() -> Value {
    json!({
        "schema": "atlas.intervention_plan/1",
        "model": "bonsai2",
        "primitives": [{
            "id": "a1",
            "module": "model.layers.0.mlp",
            "primitive": "ablate",
            "slice": {"dim": [0, 4]},
            "where": "output"
        }]
    })
}

#[test]
fn intervention_plan_legal_result_is_quiet() {
    let report = check_artifact("intervention_plan", &plan_json());
    assert!(entry_of(&report, "space.intervention_plan_consistency").ok);
}

#[test]
fn intervention_plan_empty_slice_is_flagged() {
    let mut value = plan_json();
    value["primitives"][0]["slice"]["dim"] = json!([4, 4]);
    let report = check_artifact("intervention_plan", &value);
    assert_rule_fired(&report, "space.intervention_plan_consistency");
    assert_others_quiet(&report, "space.intervention_plan_consistency");
}

fn region_json() -> Value {
    json!({
        "schema": "atlas.region_unit/1",
        "id": "r1",
        "module": "model.layers.0.attn.o",
        "dim": [0, 8]
    })
}

#[test]
fn region_unit_legal_result_is_quiet() {
    let report = check_artifact("region_unit", &region_json());
    assert!(entry_of(&report, "space.region_unit_consistent").ok);
}

#[test]
fn region_unit_reversed_slice_is_flagged() {
    let mut value = region_json();
    value["dim"] = json!([8, 2]);
    let report = check_artifact("region_unit", &value);
    assert_rule_fired(&report, "space.region_unit_consistent");
    assert_others_quiet(&report, "space.region_unit_consistent");
}

fn mechanism_json() -> Value {
    json!({
        "schema": "atlas.mechanism_candidate/1",
        "model": "synth:copy",
        "claim": "head carries the copy",
        "target": "model.layers.0.attn.h0",
        "control": "model.layers.0.mlp",
        "effect": 1.0,
        "control_effect": 0.0,
        "unit": "nat/token",
        "evidence": ["work/run.json"],
        "status": "supported"
    })
}

#[test]
fn mechanism_candidate_legal_result_is_quiet() {
    let report = check_artifact("mechanism_candidate", &mechanism_json());
    assert!(entry_of(&report, "space.mechanism_candidate_consistent").ok);
}

#[test]
fn mechanism_candidate_supported_without_evidence_is_flagged() {
    let mut value = mechanism_json();
    value["evidence"] = json!([]);
    let report = check_artifact("mechanism_candidate", &value);
    assert_rule_fired(&report, "space.mechanism_candidate_consistent");
    assert_others_quiet(&report, "space.mechanism_candidate_consistent");
}

// ---- assembly 两条：component_definition / capability_graph ----

fn component_definition_json() -> Value {
    json!({
        "schema": "atlas.component_definition/1",
        "id": "component.example.run",
        "version": "1",
        "inputs": [],
        "steps": [{"id": "s1", "operation": "atlas.compute/1", "inputs": {}}],
        "outputs": ["s1"],
        "locked_operations": {"atlas.compute/1": "1"}
    })
}

#[test]
fn component_definition_legal_result_is_quiet() {
    let report = check_artifact("component_definition", &component_definition_json());
    assert!(entry_of(&report, "assembly.composition_definition_consistent").ok);
}

#[test]
fn component_definition_dangling_output_is_flagged() {
    let mut value = component_definition_json();
    value["outputs"] = json!(["s9"]);
    let report = check_artifact("component_definition", &value);
    assert_rule_fired(&report, "assembly.composition_definition_consistent");
    assert_others_quiet(&report, "assembly.composition_definition_consistent");
}

fn capability_graph_json() -> Value {
    json!({
        "schema": "atlas.capability_graph/1",
        "nodes": [
            {"id": "operation:atlas.compute/1", "kind": "operation", "label": "compute"},
            {"id": "component:example", "kind": "component", "label": "example"}
        ],
        "edges": [{"from": "component:example", "to": "operation:atlas.compute/1", "relation": "consumes"}]
    })
}

#[test]
fn capability_graph_legal_result_is_quiet() {
    let report = check_artifact("capability_graph", &capability_graph_json());
    assert!(entry_of(&report, "assembly.capability_graph_consistent").ok);
}

#[test]
fn capability_graph_dangling_edge_is_flagged() {
    let mut value = capability_graph_json();
    value["edges"][0]["to"] = json!("operation:no_such/1");
    let report = check_artifact("capability_graph", &value);
    assert_rule_fired(&report, "assembly.capability_graph_consistent");
    assert_others_quiet(&report, "assembly.capability_graph_consistent");
}

// ---- session 三条：model_view / session / session_revalidation ----

fn model_view_json() -> Value {
    json!({
        "schema": "atlas.model_view/1",
        "id": "view.behavior.nll",
        "model": {"model": "bonsai2", "revision": "abc123"},
        "kind": "behavior",
        "producer": "atlas worker forward",
        "availability": "ready"
    })
}

#[test]
fn model_view_legal_result_is_quiet() {
    let report = check_artifact("model_view", &model_view_json());
    assert!(entry_of(&report, "session.model_view_consistent").ok);
}

#[test]
fn model_view_without_stable_identity_is_flagged() {
    let mut value = model_view_json();
    value["model"].as_object_mut().unwrap().remove("revision");
    let report = check_artifact("model_view", &value);
    assert_rule_fired(&report, "session.model_view_consistent");
    assert_others_quiet(&report, "session.model_view_consistent");
}

fn session_json() -> Value {
    json!({
        "schema": "atlas.session/1",
        "id": "sess1",
        "created_at": "2026-10-30T00:00:00Z",
        "bindings": [{"name": "main", "model": {"model": "bonsai2"}}],
        "entries": [{
            "seq": 0,
            "question": "nll 在层 0 是多少",
            "operation": "atlas probe.nll",
            "status": "ok",
            "result_ref": "artifact:sha256:aa00"
        }]
    })
}

#[test]
fn session_legal_result_is_quiet() {
    let report = check_artifact("session", &session_json());
    assert!(entry_of(&report, "session.entries_consistent").ok);
}

#[test]
fn session_ok_entry_without_result_ref_is_flagged() {
    let mut value = session_json();
    value["entries"][0]
        .as_object_mut()
        .unwrap()
        .remove("result_ref");
    let report = check_artifact("session", &value);
    assert_rule_fired(&report, "session.entries_consistent");
    assert_others_quiet(&report, "session.entries_consistent");
}

fn revalidation_json() -> Value {
    json!({
        "schema": "atlas.session_revalidation/1",
        "session": "sess1",
        "binding": "main",
        "from": {"model": "bonsai2", "revision": "abc123"},
        "to": {"model": "bonsai2", "revision": "def456"},
        "status": "must_remeasure",
        "affected_entries": [0],
        "reason": "binding main 的模型 revision 变了"
    })
}

#[test]
fn revalidation_legal_result_is_quiet() {
    let report = check_artifact("session_revalidation", &revalidation_json());
    assert!(entry_of(&report, "session.revalidation_consistent").ok);
}

#[test]
fn revalidation_must_remeasure_without_affected_entries_is_flagged() {
    let mut value = revalidation_json();
    value["affected_entries"] = json!([]);
    let report = check_artifact("session_revalidation", &value);
    assert_rule_fired(&report, "session.revalidation_consistent");
    assert_others_quiet(&report, "session.revalidation_consistent");
}
