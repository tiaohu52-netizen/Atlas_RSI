mod common;

use std::fs::{self, OpenOptions};
use std::path::Path;
use std::thread;
use std::time::{Duration, Instant};

use fs2::FileExt;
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

#[test]
fn specimen_request_can_be_run_as_a_task_and_exported_for_the_shared_checker() {
    let root = common::temp_dir("agent-specimen");
    let id = "specimen:example";
    let operation = "recursion.specimen_lab";
    let opened = call(
        &root,
        &[
            "create",
            "fixtures/specimen_lab/request.json",
            "--operation",
            operation,
            "--id",
            id,
            "--goal",
            "Compare forecasts to measured values",
            "--budget",
            "1",
        ],
    );
    assert_eq!(opened["steps"][0]["id"], operation);
    assert_eq!(call(&root, &["run", id])["status"], "completed");
    let report = root.join("report.json");
    let exported = common::atlas(&[
        "agent",
        "--root",
        root.to_str().unwrap(),
        "result",
        id,
        operation,
        "--value",
        "--out",
        report.to_str().unwrap(),
    ]);
    assert!(exported.status.success(), "{}", common::combined(&exported));
    let value: Value = serde_json::from_slice(&fs::read(&report).unwrap()).unwrap();
    assert_eq!(value["schema"], "atlas.specimen_lab_report/1");
    let checked = common::atlas(&["check", report.to_str().unwrap(), "--json"]);
    assert!(checked.status.success(), "{}", common::combined(&checked));
    let check_report: Value = serde_json::from_slice(&checked.stdout).unwrap();
    assert_eq!(check_report["ok"], true);
    assert!(check_report["checks"]
        .as_array()
        .is_some_and(|checks| !checks.is_empty()));
}

fn delta(before: Value, actor: &str) -> Value {
    let after = json!({
        "key": "example", "kind": "vector", "unit": "count", "shape": [2], "values": [3.0, 5.0],
        "caliber": {"estimator": "e", "rowset": "r", "n": 1, "aggregation": "mean", "scope": "test", "extra": {}}
    });
    json!({
        "id": "delta", "kind": "invoke", "actor": actor,
        "invocation": {
            "operation": "explore.delta",
            "inputs": {
                "a": before,
                "b": { "kind": "inline", "value": { "schema": "atlas.explore_readout/1", "value": after } }
            }
        }
    })
}

#[test]
fn another_caller_supplies_missing_input_and_uses_saved_output() {
    let root = common::temp_dir("agent-handoff");
    let task = root.join("task.json");
    let replacement = root.join("replacement.json");
    let id = "检查点:对照";
    common::write_json(
        &task,
        &json!({
            "schema": "atlas.agent_task_request/1",
            "id": id, "goal": "Compare two measured vectors", "budget": 3,
            "steps": [
                delta(json!({"kind": "missing", "schema": "atlas.explore_readout/1", "reason": "baseline not supplied"}), "first"),
                {"id": "sign", "kind": "invoke", "actor": "second", "invocation": {
                    "operation": "explore.sign",
                    "inputs": {"delta": {"kind": "step", "step": "delta", "schema": "atlas.explore_delta/1", "pointer": ""}}
                }}
            ]
        }),
    );
    assert_eq!(call(&root, &["create", task.to_str().unwrap()])["used"], 0);
    let blocked = call(&root, &["run", id]);
    assert_eq!(blocked["used"], 1);
    assert_eq!(blocked["steps"][0]["attempts"][0]["status"], "needs_input");
    assert_eq!(blocked["steps"][1]["attempts"], json!([]));
    let baseline = json!({
        "kind": "inline", "value": {"schema": "atlas.explore_readout/1", "value": {
            "key": "example", "kind": "vector", "unit": "count", "shape": [2], "values": [1.0, 2.0],
            "caliber": {"estimator": "e", "rowset": "r", "n": 1, "aggregation": "mean", "scope": "test", "extra": {}}
        }}
    });
    common::write_json(&replacement, &delta(baseline, "second"));
    call(
        &root,
        &[
            "retry",
            id,
            "delta",
            "--with",
            replacement.to_str().unwrap(),
        ],
    );
    call(&root, &["pause", id]);
    assert_eq!(call(&root, &["run", id])["used"], 1);
    call(&root, &["resume", id]);
    call(&root, &["run", id, "--background"]);
    let deadline = Instant::now() + Duration::from_secs(15);
    let completed = loop {
        let state = call(&root, &["show", id]);
        if state["status"] == "completed" {
            break state;
        }
        assert!(Instant::now() < deadline, "{state}");
        thread::sleep(Duration::from_millis(30));
    };
    assert_eq!(completed["used"], 3);
    assert_eq!(
        completed["steps"][0]["attempts"][1]["request"]["actor"],
        "second"
    );
    let measured = call(&root, &["result", id, "delta"]);
    assert_eq!(measured["output"]["value"]["values"], json!([2.0, 3.0]));
    let binding = &completed["steps"][0]["attempts"][1]["binding"];
    assert_eq!(binding["kind"], "artifact");
    assert_eq!(call(&root, &["result", id, "sign"])["status"], "ready");
    assert_eq!(
        call(&root, &["result", id, "delta", "--attempt", "1"])["status"],
        "needs_input"
    );
    assert_eq!(call(&root, &["list"])[0]["id"], id);

    let follow_up = root.join("other-task.json");
    common::write_json(
        &follow_up,
        &json!({
            "schema": "atlas.agent_task_request/1",
            "id": "reuse", "goal": "Use the earlier task's stored result", "budget": 1,
            "steps": [{"id": "reuse-sign", "kind": "invoke", "invocation": {
                "operation": "explore.sign", "inputs": {"delta": binding}
            }}]
        }),
    );
    call(&root, &["create", follow_up.to_str().unwrap()]);
    assert_eq!(call(&root, &["run", "reuse"])["status"], "completed");
    assert_eq!(
        call(&root, &["result", "reuse", "reuse-sign"]),
        call(&root, &["result", id, "sign"])
    );
}

#[test]
fn interrupted_attempt_is_recognized_when_its_runner_releases_the_lock() {
    let root = common::temp_dir("agent-interruption");
    let file = root.join("task.json");
    common::write_json(
        &file,
        &json!({
            "schema": "atlas.agent_task_request/1",
            "id": "interrupt", "goal": "Recover a pending attempt", "budget": 2,
            "steps": [delta(json!({"kind": "missing", "schema": "atlas.explore_readout/1", "reason": "missing"}), "first")]
        }),
    );
    call(&root, &["create", file.to_str().unwrap()]);
    let mut task = call(&root, &["run", "interrupt"]);
    let record = fs::read_dir(root.join("tasks"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let runner = OpenOptions::new()
        .read(true)
        .write(true)
        .open(record.join("runner.lock"))
        .unwrap();
    FileExt::lock_exclusive(&runner).unwrap();
    task["steps"][0]["attempts"][0]["status"] = json!("running");
    task["steps"][0]["attempts"][0]["ended_ms"] = Value::Null;
    common::write_json(&record.join("task.json"), &task);
    assert_eq!(call(&root, &["show", "interrupt"])["status"], "running");
    drop(runner);
    let recovered = call(&root, &["show", "interrupt"]);
    assert_eq!(recovered["status"], "needs_attention");
    assert_eq!(
        recovered["steps"][0]["attempts"][0]["status"],
        "interrupted"
    );
    assert_eq!(recovered["used"], 1);
}
