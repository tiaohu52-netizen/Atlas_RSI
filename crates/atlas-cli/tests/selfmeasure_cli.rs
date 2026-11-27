use std::fs;
use std::path::PathBuf;
use std::process::Command;

use serde_json::{json, Value};

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "atlas-selfmeasure-cli-{}-{name}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn atlas() -> Command {
    Command::new(env!("CARGO_BIN_EXE_atlas"))
}

fn v3(pathway_ids: &[&str]) -> Value {
    json!({
        "schema": "atlas.declaration/3",
        "model": "test:model",
        "pathways": pathway_ids.iter().map(|id| json!({
            "id": id,
            "role": "attention-like",
            "kind": "attention",
            "computes": "attn"
        })).collect::<Vec<_>>(),
        "observables": [{
            "quantity": "attn.entropy",
            "path": "attention-like:L",
            "computes": "entropy",
            "unit": "nat",
            "axis": ["head"],
            "estimator": "test",
            "scope": "n/a"
        }]
    })
}

fn v4_for_groups() -> Value {
    json!({
        "schema": "atlas.declaration/4",
        "model": "test:model",
        "pathways": [],
        "observables": [],
        "measurements": [
            {"id": "m1", "quantity": "q", "pathway": "p", "unit": "nat"},
            {"id": "m2", "quantity": "q", "pathway": "p", "unit": "nat"}
        ]
    })
}

fn write(path: &std::path::Path, value: &Value) {
    fs::write(path, format!("{}\n", serde_json::to_string_pretty(value).unwrap())).unwrap();
}

#[test]
fn selfmeasure_check_accepts_valid_declaration() {
    let dir = temp_dir("valid");
    let declaration = dir.join("declaration.json");
    write(&declaration, &v3(&["p0", "p1"]));

    let result = atlas()
        .args(["selfmeasure", "check", "--declaration"])
        .arg(&declaration)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
}

#[test]
fn selfmeasure_check_rejects_duplicate_pathway_and_plan_is_strict() {
    let dir = temp_dir("duplicate");
    let declaration = dir.join("declaration.json");
    write(&declaration, &v3(&["p0", "p0"]));

    let check = atlas()
        .args(["selfmeasure", "check", "--declaration"])
        .arg(&declaration)
        .output()
        .unwrap();
    assert_eq!(check.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&check.stdout).contains("声明"));

    let plan = atlas()
        .args(["selfmeasure", "plan", "--declaration"])
        .arg(&declaration)
        .output()
        .unwrap();
    assert_eq!(plan.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&plan.stderr).contains("声明检查未通过"));
}

#[test]
fn selfmeasure_groups_outputs_measurement_identity() {
    let dir = temp_dir("groups");
    let declaration = dir.join("declaration.json");
    write(&declaration, &v4_for_groups());

    let result = atlas()
        .args(["selfmeasure", "groups", "--declaration"])
        .arg(&declaration)
        .arg("--json")
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&result.stderr)
    );
    let doc: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(doc["groups"].as_array().unwrap().len(), 1);
    assert_eq!(doc["groups"][0]["n"], 2);
    assert_eq!(doc["groups"][0]["n_provided"], 0);
}
