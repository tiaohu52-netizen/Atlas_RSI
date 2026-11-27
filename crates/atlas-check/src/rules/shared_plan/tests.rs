use super::*;
use serde_json::json;

#[test]
fn valid_plan_and_result_pass() {
    let plan = json!({
        "schema": "atlas.shared_plan/1",
        "id": "p",
        "globals": {"a": {"schema": "atlas.value.number/1", "value": 1}},
        "nodes": [{
            "id": "n1",
            "operation": "check.artifact",
            "effect": "read",
            "inputs": {"artifact": "global:a"},
            "output_schema": "atlas.check_report/1"
        }],
        "roots": ["n1"]
    });
    assert!(check_shared_plan(&plan).is_empty());
    let result = json!({
        "schema": "atlas.shared_plan_result/1",
        "id": "p",
        "complete": true,
        "evaluations": 1,
        "cache_hits": 0,
        "roots": ["n1"],
        "root_schemas": {"n1": "atlas.check_report/1"},
        "steps": {
            "n1": {
                "status": "ready",
                "operation": "check.artifact",
                "output": {"schema": "atlas.check_report/1", "value": {"ok": true}}
            }
        }
    });
    assert!(check_shared_plan_result(&result).is_empty());
}

#[test]
fn plan_law_rejects_unknown_roots_globals_actions_and_orphans() {
    let plan = json!({
        "schema": "atlas.shared_plan/1",
        "id": "p",
        "globals": {},
        "nodes": [
            {
                "id": "n1",
                "operation": "check.artifact",
                "effect": "action",
                "inputs": {"artifact": "global:missing"},
                "output_schema": "atlas.check_report/1"
            },
            {
                "id": "orphan",
                "operation": "check.artifact",
                "effect": "read",
                "inputs": {},
                "output_schema": "atlas.check_report/1"
            }
        ],
        "roots": ["not_a_node"]
    });
    let violations = check_shared_plan(&plan);
    let text = violations.iter().map(|item| item.at.as_str()).collect::<Vec<_>>().join("\n");
    assert!(text.contains("global `missing`"), "{text}");
    assert!(text.contains("unknown cell") || text.contains("不是已声明 node"), "{text}");
    assert!(text.contains("effect `action`"), "{text}");
    assert!(text.contains("不可达"), "{text}");
}

#[test]
fn result_law_rejects_false_complete_and_schema_drift() {
    let result = json!({
        "schema": "atlas.shared_plan_result/1",
        "id": "p",
        "complete": true,
        "evaluations": 0,
        "cache_hits": 0,
        "roots": ["n1"],
        "root_schemas": {"n1": "atlas.check_report/1"},
        "steps": {
            "n1": {
                "status": "blocked",
                "operation": "check.artifact",
                "output": {"schema": "atlas.value.number/1", "value": 1}
            }
        }
    });
    let violations = check_shared_plan_result(&result);
    let text = violations.iter().map(|item| item.at.as_str()).collect::<Vec<_>>().join("\n");
    assert!(text.contains("complete=true"), "{text}");
    assert!(text.contains("不一致"), "{text}");
}

fn derived_result() -> Value {
    json!({
        "schema": "atlas.shared_plan_result/1",
        "id": "p",
        "complete": true,
        "evaluations": 1,
        "cache_hits": 1,
        "roots": ["r"],
        "root_schemas": {"r": "atlas.value.scalar/1"},
        "steps": {
            "r": {
                "status": "cached",
                "operation": "arithmetic.scale",
                "key": "sha256:request",
                "hit_kind": "derived",
                "output": {"schema": "atlas.value.scalar/1", "value": 10.0},
                "derivation": {
                    "source_key": "sha256:source",
                    "source_schema": "atlas.value.scalar/1",
                    "source_semantic": {
                        "model_identity": "model:abc",
                        "unit": "nats",
                        "estimator": "mean",
                        "scope": {"split": "test"},
                        "condition": {"seed": "1"}
                    },
                    "request_semantic": {
                        "model_identity": "model:abc",
                        "unit": "nats",
                        "estimator": "std",
                        "scope": {"split": "test"},
                        "condition": {"seed": "1"}
                    },
                    "plan": {
                        "schema": "atlas.shared_plan/1",
                        "id": "derive",
                        "globals": {
                            "source": {"schema": "atlas.value.scalar/1", "value": 5.0},
                            "factor": {"schema": "atlas.value.scalar/1", "value": 2.0}
                        },
                        "nodes": [{
                            "id": "derive",
                            "operation": "arithmetic.scale",
                            "effect": "read",
                            "inputs": {"value": "global:source", "factor": "global:factor"},
                            "output_schema": "atlas.value.scalar/1"
                        }],
                        "roots": ["derive"]
                    },
                    "source_global": "source",
                    "conditioned": [],
                    "normalization": ["derive"],
                    "gates": {
                        "model": true,
                        "unit": true,
                        "scope": true,
                        "condition": true,
                        "estimator": true
                    },
                    "l2_nodes": ["derive"]
                }
            }
        }
    })
}

#[test]
fn derived_record_with_sound_gates_and_legal_plan_passes() {
    assert!(check_cache_subsumption(&derived_result()).is_empty());
}

#[test]
fn derived_record_cannot_lie_about_gates() {
    let mut result = derived_result();
    result["steps"]["r"]["derivation"]["request_semantic"]["unit"] = json!("bits");
    let text = check_cache_subsumption(&result)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("gates 声明与可复算结果不一致"), "{text}");
}

#[test]
fn derived_record_requires_full_l2_declaration() {
    let mut result = derived_result();
    result["steps"]["r"]["derivation"]["l2_nodes"] = json!([]);
    let text = check_cache_subsumption(&result)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("l2_nodes 未覆盖"), "{text}");
}

#[test]
fn derived_hit_without_record_is_rejected() {
    let mut result = derived_result();
    result["steps"]["r"]
        .as_object_mut()
        .unwrap()
        .remove("derivation");
    let text = check_cache_subsumption(&result)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("没有 derivation 记录"), "{text}");
}

#[test]
fn derived_plan_must_be_structurally_legal() {
    let mut result = derived_result();
    result["steps"]["r"]["derivation"]["plan"]["nodes"][0]["effect"] = json!("action");
    let text = check_cache_subsumption(&result)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("派生计划结构违规"), "{text}");
}
