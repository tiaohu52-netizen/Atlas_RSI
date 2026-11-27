mod common;

use common::{atlas, temp_dir, write_json};
use serde_json::{json, Value};
use std::fs;

#[test]
fn anonymous_weight_index_discovers_candidates_and_passes_contract_check() {
    let mut tensors = serde_json::Map::new();
    for layer in 0..4 {
        for expert in 0..3 {
            let prefix = format!("opaque.{layer}.{expert}");
            tensors.insert(format!("{prefix}.left"), json!([8, 16]));
            tensors.insert(format!("{prefix}.right"), json!([16, 8]));
        }
    }
    let index = json!({
        "schema": "atlas.weight_index/1",
        "origin": "anonymous-cli-fixture",
        "kind": "safetensors",
        "metadata": {},
        "tensors": tensors,
    });
    let request = json!({
        "operation": "weights.discover",
        "inputs": {
            "index": {
                "kind": "inline",
                "value": {"schema": "atlas.weight_index/1", "value": index}
            }
        }
    });
    let dir = temp_dir("weight-discovery");
    let request_path = dir.join("request.json");
    let result_path = dir.join("result.json");
    let output_path = dir.join("discovery.json");
    write_json(&request_path, &request);

    let result = atlas(&[
        "component", "invoke", request_path.to_str().unwrap(), "--out", result_path.to_str().unwrap(),
    ]);
    assert!(result.status.success(), "{}", common::combined(&result));
    let result: Value = serde_json::from_slice(&fs::read(&result_path).unwrap()).unwrap();
    assert_eq!(result["status"], "ready");
    assert_eq!(result["output"]["schema"], "atlas.weight_discovery/1");
    assert_eq!(result["output"]["value"]["tensor_count"], 24);
    assert!(result["output"]["value"]["numeric_slot_bundles"]
        .as_array().unwrap().iter().any(|bundle| {
            bundle["coordinate_rank"] == 2
                && bundle["instances"] == 12
                && bundle["shape_consistent"] == true
        }));

    write_json(&output_path, &result["output"]["value"]);
    let checked = atlas(&["check", output_path.to_str().unwrap(), "--json"]);
    assert!(checked.status.success(), "{}", common::combined(&checked));
    let checked: Value = serde_json::from_slice(&checked.stdout).unwrap();
    assert_eq!(checked["ok"], true);
}
