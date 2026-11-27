//! `atlas consume` 的统一消费 + 呈现闸：任意 bundle 既被消费（标注来源/协议版本），
//! 也在人类模式被呈现成卡片（与 `atlas report` 同一呈现器）。没有只供直读的终点。
//!
//! 真实子进程 + 真实协议形状，不测任何模型。

mod common;

use std::fs;

use common::{atlas, combined, temp_dir};
use serde_json::{json, Value};

fn bundle_line() -> Value {
    json!({"bundle": {
        "key": "loss.demo", "kind": "vector", "unit": "nats", "level": "l1",
        "value": {"shape": [2], "data": [1.0, 2.0]},
        "caliber": {"estimator": "model.native_causal_loss", "rowset": "r", "n": 2,
                    "aggregation": "native loss per sample", "scope": "labels != -100"},
        "meta": {"plain": "每样本原生损失"},
        "axes": {"sample": {"name": "sample", "labels": ["a", "b"]}}
    }})
}

fn write_ndjson(tag: &str, lines: &[Value]) -> std::path::PathBuf {
    let dir = temp_dir(tag);
    let path = dir.join("in.ndjson");
    let text = lines
        .iter()
        .map(|v| serde_json::to_string(v).unwrap())
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(&path, text).unwrap();
    path
}

#[test]
fn json_mode_annotates_and_preserves_bundle() {
    let path = write_ndjson("consume-json", &[bundle_line()]);
    let out = atlas(&["consume", "--input", path.to_str().unwrap(), "--json"]);
    assert!(out.status.success(), "{}", combined(&out));
    let doc: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(doc["consumer"], "atlas.consume");
    assert_eq!(doc["source"], "worker");
    assert!(doc["protocol_version"].is_string());
    assert_eq!(doc["result"]["bundle"]["key"], "loss.demo");
    assert_eq!(doc["result"]["bundle"]["caliber"]["n"], 2);
}

#[test]
fn human_mode_presents_bundle_as_card() {
    let path = write_ndjson("consume-card", &[bundle_line()]);
    let out = atlas(&["consume", "--input", path.to_str().unwrap()]);
    assert!(out.status.success(), "{}", combined(&out));
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("[worker · protocol v"), "{text}");
    assert!(text.contains("loss.demo"), "{text}");
    assert!(text.contains("单位=nats"), "{text}");
    assert!(text.contains("估计器=model.native_causal_loss"), "{text}");
    assert!(text.contains("┗ 每样本原生损失"), "{text}");
}

#[test]
fn non_bundle_artifact_is_still_consumed() {
    let component = json!({"schema": "atlas.demo/1", "value": 7});
    let path = write_ndjson("consume-component", &[component.clone()]);
    let out = atlas(&["consume", "--input", path.to_str().unwrap(), "--json"]);
    assert!(out.status.success(), "{}", combined(&out));
    let doc: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(doc["source"], "component");
    assert_eq!(doc["result"], component);

    let human = atlas(&["consume", "--input", path.to_str().unwrap()]);
    assert!(human.status.success(), "{}", combined(&human));
    let text = String::from_utf8_lossy(&human.stdout);
    assert!(text.contains("atlas.demo/1"), "{text}");
}

#[test]
fn mixed_bundle_and_done_lines_all_consumed() {
    let done = json!({"done": {"n_rows": 2, "n_errors": 0, "level": "l1"}});
    let path = write_ndjson("consume-mixed", &[bundle_line(), done]);
    let out = atlas(&["consume", "--input", path.to_str().unwrap(), "--json"]);
    assert!(out.status.success(), "{}", combined(&out));
    let doc: Value = serde_json::from_slice(&out.stdout).unwrap();
    let arr = doc.as_array().expect("两条结果应为数组");
    assert_eq!(arr.len(), 2);
    assert_eq!(arr[0]["result"]["bundle"]["key"], "loss.demo");
    assert_eq!(arr[1]["result"]["done"]["n_rows"], 2);
}