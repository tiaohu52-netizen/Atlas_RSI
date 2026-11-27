//! `atlas compute check` 的通用身份可比性端到端测试。

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("CARGO_MANIFEST_DIR 应在 <root>/crates/atlas-cli")
        .to_path_buf()
}

fn temp_dir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "atlas-cli-compute-identity-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_json(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_string_pretty(value).unwrap()).unwrap();
}

#[test]
fn compute_check_rejects_declared_task_identity_conflict() {
    let dir = temp_dir();
    let identity = |task: &str| {
        json!({
            "unit": "count",
            "estimator": "measured",
            "scope": "train",
            "model": "m",
            "corpus": "d",
            "task": task
        })
    };
    let computation = json!({
        "schema": "atlas.computation/2",
        "id": "test.task-identity",
        "inputs": [],
        "nodes": [
            {
                "id": "a", "op": "measure.synthetic", "level": "l1",
                "outputs": [{"name": "out", "identity": identity("task-a")}]
            },
            {
                "id": "b", "op": "measure.synthetic", "level": "l1",
                "outputs": [{"name": "out", "identity": identity("task-b")}]
            },
            {
                "id": "sum", "op": "atlas.add", "level": "l2",
                "args": [
                    {"port": "x", "node": "a", "output": "out"},
                    {"port": "y", "node": "b", "output": "out"}
                ],
                "outputs": [{"name": "sum", "identity": identity("task-a")}]
            }
        ],
        "outputs": [{
            "id": "o.sum", "node": "sum", "port": "sum", "quantity": "q",
            "scope": "train", "unit": "count", "estimator": "measured"
        }]
    });
    let path = dir.join("computation.json");
    write_json(&path, &computation);

    let output = Command::new(env!("CARGO_BIN_EXE_atlas"))
        .current_dir(workspace_root())
        .args(["compute", "check", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(text.contains("graph.identity_comparability"), "{text}");
    assert!(text.contains("task"), "{text}");
}

#[test]
fn compute_result_echoes_declared_task_and_frame() {
    let dir = temp_dir();
    let identity = json!({
        "unit": "count",
        "estimator": "measured",
        "scope": "train",
        "model": "m",
        "corpus": "d",
        "task": "task-a",
        "frame": "frame-a"
    });
    let computation = json!({
        "schema": "atlas.computation/2",
        "id": "test.task-frame-echo",
        "objects": [
            {"id": "m", "kind": "model", "identity": {}},
            {"id": "d", "kind": "corpus", "identity": {}},
            {"id": "task-a", "kind": "task", "identity": {}}
        ],
        "inputs": [],
        "nodes": [
            {
                "id": "one", "op": "atlas.const", "level": "l2",
                "params": {"value": 1},
                "outputs": [{"name": "value", "identity": identity}]
            },
            {
                "id": "two", "op": "atlas.const", "level": "l2",
                "params": {"value": 2},
                "outputs": [{"name": "value", "identity": identity}]
            },
            {
                "id": "sum", "op": "atlas.add", "level": "l2",
                "args": [
                    {"port": "x", "node": "one", "output": "value"},
                    {"port": "y", "node": "two", "output": "value"}
                ],
                "outputs": [{"name": "sum", "identity": identity}]
            }
        ],
        "outputs": [{
            "id": "o.sum", "node": "sum", "port": "sum", "quantity": "q",
            "scope": "train", "unit": "count", "estimator": "measured",
            "model": "m", "corpus": "d", "task": "task-a", "frame": "frame-a"
        }]
    });
    let path = dir.join("computation.json");
    write_json(&path, &computation);

    let output = Command::new(env!("CARGO_BIN_EXE_atlas"))
        .current_dir(workspace_root())
        .args(["compute", "run", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["outputs"][0]["task"], "task-a");
    assert_eq!(result["outputs"][0]["frame"], "frame-a");
}

