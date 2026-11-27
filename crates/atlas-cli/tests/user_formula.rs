//! 用户公式随计算包经 CLI 检查、执行与派发保存。

mod common;

use common::{atlas, combined, temp_dir, write_json};
use serde_json::{json, Value};

#[test]
fn user_formula_is_checked_executed_and_saved_in_dispatch() {
    let dir = temp_dir("user-formula-cli");
    let input = dir.join("computation.json");
    let dispatch = dir.join("dispatch.json");
    let source = "formula triple<u>(x: u) -> u = x * 3";
    write_json(
        &input,
        &json!({
            "schema": "atlas.computation/2", "id": "custom.cli",
            "inputs": [{"id": "x", "role": "artifact", "unit": "count", "value": 4}],
            "nodes": [{
                "id": "n", "op": "atlas.triple", "level": "l2",
                "args": [{"port": "x", "input": "x"}],
                "outputs": [{"name": "value", "identity": {"unit": "count", "estimator": "analytic"}}]
            }],
            "outputs": [{"id": "o", "node": "n", "port": "value", "quantity": "scaled",
                         "unit": "count", "estimator": "analytic"}],
            "meta": {"formula_sources": [source]}
        }),
    );
    let input = input.to_str().unwrap();
    for args in [
        vec!["compute", "check", input],
        vec!["check", input, "--json"],
    ] {
        let check = atlas(&args);
        assert!(check.status.success(), "{}", combined(&check));
    }
    let run = atlas(&[
        "compute",
        "run",
        input,
        "--dispatch-out",
        dispatch.to_str().unwrap(),
    ]);
    assert!(run.status.success(), "{}", combined(&run));
    let result: Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(result["outputs"][0]["value"], json!(12.0));
    let saved: Value = serde_json::from_slice(&std::fs::read(dispatch).unwrap()).unwrap();
    assert_eq!(saved["computation"]["meta"]["formula_sources"][0], source);

    // 有内部结果时 auto 无需外部后端或注册目录。
    let automatic = atlas(&["compute", "run", input, "--backend", "auto"]);
    assert!(automatic.status.success(), "{}", combined(&automatic));
    let automatic: Value = serde_json::from_slice(&automatic.stdout).unwrap();
    assert_eq!(automatic["outputs"][0]["value"], json!(12.0));
}

#[test]
fn formula_check_rejects_definitions_that_shadow_runtime_primitives() {
    let dir = temp_dir("formula-shadow");
    let input = dir.join("shadow.atlas");
    for source in [
        "formula add(x: scalar) -> scalar = x",
        "formula sum(x: scalar) -> scalar = x",
    ] {
        std::fs::write(&input, source).unwrap();
        let check = atlas(&["formula", "check", input.to_str().unwrap(), "--json"]);
        assert!(!check.status.success(), "{}", combined(&check));
        let report: Value = serde_json::from_slice(&check.stdout).unwrap();
        assert_eq!(report["kind"], "syntax");
    }
}
