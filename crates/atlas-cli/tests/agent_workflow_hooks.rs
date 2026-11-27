mod common;

use std::fs;
use std::path::Path;

use serde_json::{json, Value};

fn call(root: &Path, args: &[&str]) -> Value {
    let mut command = vec!["agent", "--root", root.to_str().unwrap(), "--json"];
    command.extend_from_slice(args);
    let output = common::atlas(&command);
    assert!(
        output.status.success(),
        "{:?}: {}",
        args,
        common::combined(&output)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn comp_doc(id: &str) -> Value {
    json!({
        "schema": "atlas.computation/2",
        "id": id,
        "inputs": [{"id": "kappa", "role": "artifact", "unit": "scalar", "value": 5.0}],
        "nodes": [{
            "id": "eval",
            "op": "atlas.paper_gd_contraction_factor",
            "level": "l2",
            "args": [{"port": "kappa", "input": "kappa"}],
            "outputs": [{"name": "value", "identity": {"unit": "scalar", "estimator": "analytic"}}]
        }],
        "outputs": [{
            "id": "result",
            "node": "eval",
            "port": "value",
            "quantity": "formula_value",
            "unit": "scalar",
            "estimator": "analytic"
        }]
    })
}

#[test]
fn workflow_dag_conditional_branching_loop_and_lifecycle_hooks() {
    let root = common::temp_dir("agent-workflow-hooks");
    let task_file = root.join("workflow.json");
    let id = "workflow-dag-hooks";

    // Build a DAG where:
    // - `second_dep` depends on `first` (listed out of order to verify DAG scheduling)
    // - `skipped_branch` runs only when `first` is `error` (so it must be Skipped without consuming budget)
    // - `looped` runs up to 2 iterations via `loop_spec`
    // - Task-level `pre_step` / `post_step` / `on_skipped` telemetry hooks record to `hooks.ndjson`
    let doc = json!({
        "schema": "atlas.agent_task_request/1",
        "id": id,
        "goal": "Verify DAG ordering, conditional branching, bounded loop, and lifecycle hooks",
        "budget": 6,
        "hooks": [
            {"event": "pre_task", "action": {"kind": "emit_telemetry", "channel": "task.life", "tag": "start"}},
            {"event": "post_step", "action": {"kind": "emit_telemetry", "channel": "step.life", "tag": "done"}},
            {"event": "on_skipped", "action": {"kind": "emit_telemetry", "channel": "step.skip", "tag": "branch"}}
        ],
        "steps": [
            {
                "id": "second_dep",
                "depends_on": ["first"],
                "kind": "invoke",
                "invocation": {
                    "operation": "explore.sign",
                    "inputs": {
                        "delta": {"kind": "step", "step": "first", "schema": "atlas.explore_delta/1", "pointer": ""}
                    }
                }
            },
            {
                "id": "skipped_branch",
                "depends_on": ["first"],
                "when": {"kind": "step_status", "step": "first", "status": "error"},
                "kind": "invoke",
                "invocation": {
                    "operation": "compute.evaluate",
                    "inputs": {
                        "computation": {
                            "kind": "inline",
                            "value": {"schema": "atlas.computation/2", "value": comp_doc("c-skip")}
                        }
                    }
                }
            },
            {
                "id": "first",
                "kind": "invoke",
                "invocation": {
                    "operation": "explore.delta",
                    "inputs": {
                        "a": {"kind": "inline", "value": {"schema": "atlas.explore_readout/1", "value": {
                            "key": "example", "kind": "vector", "unit": "count", "shape": [2], "values": [1.0, 2.0],
                            "caliber": {"estimator": "e", "rowset": "r", "n": 1, "aggregation": "mean", "scope": "test", "extra": {}}
                        }}},
                        "b": {"kind": "inline", "value": {"schema": "atlas.explore_readout/1", "value": {
                            "key": "example", "kind": "vector", "unit": "count", "shape": [2], "values": [3.0, 5.0],
                            "caliber": {"estimator": "e", "rowset": "r", "n": 1, "aggregation": "mean", "scope": "test", "extra": {}}
                        }}}
                    }
                }
            },
            {
                "id": "looped",
                "depends_on": ["second_dep"],
                "loop_spec": {
                    "max_iterations": 2,
                    "until": {"kind": "step_status", "step": "looped", "status": "error"}
                },
                "kind": "invoke",
                "invocation": {
                    "operation": "compute.evaluate",
                    "inputs": {
                        "computation": {
                            "kind": "inline",
                            "value": {"schema": "atlas.computation/2", "value": comp_doc("c-loop")}
                        }
                    }
                }
            }
        ]
    });
    common::write_json(&task_file, &doc);

    let validated = call(&root, &["validate", task_file.to_str().unwrap()]);
    assert_eq!(validated["valid"], true, "{validated}");

    call(&root, &["create", task_file.to_str().unwrap()]);
    let done = call(&root, &["run", id]);
    assert_eq!(done["status"], "completed", "{done}");
    // first (1) + second_dep (1) + looped (2 iterations) = 4 budget used (skipped_branch uses 0)
    assert_eq!(done["used"], 4, "{done}");
    assert_eq!(done["steps"][1]["attempts"][0]["status"], "skipped");
    assert_eq!(done["steps"][3]["attempts"].as_array().unwrap().len(), 2);
    assert!(done["hook_events_count"].as_u64().unwrap() >= 5);

    // Verify hooks.ndjson recorded lifecycle events cleanly
    let tasks = fs::read_dir(root.join("tasks")).unwrap().next().unwrap().unwrap().path();
    let hook_log = fs::read_to_string(tasks.join("hooks.ndjson")).unwrap();
    assert!(hook_log.contains("pre_task"));
    assert!(hook_log.contains("post_step"));
    assert!(hook_log.contains("on_skipped"));
}

#[test]
fn guard_hook_enforces_status_and_when_fallback_recovers() {
    let root = common::temp_dir("agent-workflow-guard");
    let task_file = root.join("guard.json");
    let id = "workflow-guard-fallback";
    let doc = json!({
        "schema": "atlas.agent_task_request/1",
        "id": id,
        "goal": "Verify guard hook rejection and conditional fallback continuation",
        "budget": 4,
        "steps": [
            {
                "id": "primary",
                "continue_on_non_ready": true,
                "hooks": [
                    {"event": "post_step", "action": {"kind": "guard", "require_ready": true}}
                ],
                "kind": "invoke",
                "invocation": {
                    "operation": "explore.delta",
                    "inputs": {
                        "a": {"kind": "missing", "schema": "atlas.explore_readout/1", "reason": "missing a"},
                        "b": {"kind": "missing", "schema": "atlas.explore_readout/1", "reason": "missing b"}
                    }
                }
            },
            {
                "id": "fallback",
                "depends_on": ["primary"],
                "when": {"kind": "step_status", "step": "primary", "status": "error"},
                "kind": "invoke",
                "invocation": {
                    "operation": "compute.evaluate",
                    "inputs": {
                        "computation": {
                            "kind": "inline",
                            "value": {"schema": "atlas.computation/2", "value": comp_doc("c-fallback")}
                        }
                    }
                }
            }
        ]
    });
    common::write_json(&task_file, &doc);
    call(&root, &["create", task_file.to_str().unwrap()]);
    let done = call(&root, &["run", id]);
    assert_eq!(done["status"], "completed", "{done}");
    assert_eq!(done["steps"][0]["attempts"][0]["status"], "error");
    assert!(done["steps"][0]["attempts"][0]["error"].as_str().unwrap().contains("hook guard"));
    assert_eq!(done["steps"][1]["attempts"][0]["status"], "ready");
}
