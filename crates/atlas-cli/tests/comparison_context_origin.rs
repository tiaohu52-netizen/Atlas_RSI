//! 观测口径的出处：bundle 派生的结果是见证，手填的 measurement_context 只是声明。
//!
//! 这三条回归守住同一件事：**口径写得一样不等于观测条件一样**。
//! 只有上游测量记录（worker bundle、或 lineage 指回 bundle 来源的计算结果）
//! 才能支撑「两侧可比」的结论；调用方手填的口径只能暴露冲突。

mod common;

use base64::{engine::general_purpose::STANDARD, Engine};
use common::{atlas, combined, temp_dir, write_json};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("CARGO_MANIFEST_DIR 应在 <root>/crates/atlas-cli")
        .to_path_buf()
}

/// 一份 worker 形状的 `atlas.bundle/2`：module 轴一个标签，口径里带
/// eval_pos / 样本 / 调用序号 / 设备（worker `op=measure` 写下的那些字段）。
fn measure_bundle(dir: &Path, name: &str, position: i64, reading: f64, sample_sha: &str) -> PathBuf {
    let path = dir.join(name);
    let value = STANDARD.encode(reading.to_le_bytes());
    write_json(
        &path,
        &json!({
            "schema": "atlas.bundle/2",
            "key": "measure.readout.nll",
            "kind": "vector",
            "unit": "nll",
            "axes": {"module": {"name": "module", "labels": ["lm_head"]}},
            "caliber": {
                "estimator": "measure.nll",
                "rowset": "request:input_ids",
                "n": 1,
                "aggregation": "mean_over_rows",
                "scope": "n/a",
                "extra": {
                    "plan": "plan(inline)",
                    "model": "fixture:synth",
                    "device": "cpu",
                    "source_dtype": "float32",
                    "n_plan_items": 1,
                    "n_plan_missing": 0,
                    "cut_tokens": 0,
                    "n_pathways": 1,
                    "n_per_pathway": {"lm_head": 1},
                    "sample_identity": "sha256:atlas-token-ids-json-v1",
                    "samples_per_pathway": {"lm_head": [{"index": 0, "token_sha256": sample_sha}]},
                    "computes": "nll",
                    "invocation_per_pathway": {"lm_head": null},
                    "eval_pos": [position]
                }
            },
            "provenance": {
                "artifact": "fixture:synth",
                "script": "atlas_worker --request",
                "model_hash": "sha256:weights:fixture",
                "snapshot_id": "test",
                "created": "2026-10-31T00:00:00+0000"
            },
            "meta": {"meaning": "fixture reading", "primary_axis": "module"},
            "value": {"dtype": "f64", "shape": [1], "data_base64": value}
        }),
    );
    path
}

/// bundle 观测 ⇒ 计算结果：口径由图从 bundle 输入派生，lineage 指回 bundle 来源。
fn result_from_bundle(dir: &Path, name: &str, bundle: &Path, factor: f64, position: i64) -> PathBuf {
    let computation = dir.join(format!("{name}.computation.json"));
    write_json(
        &computation,
        &json!({
            "schema": "atlas.computation/2",
            "id": format!("observation.{name}"),
            "inputs": [{
                "id": "x", "role": "artifact",
                "meta": {"bundle_observation": {
                    "path": bundle.to_string_lossy(),
                    "module": "lm_head",
                    "model_witness": "sha256:weights:fixture"
                }}
            }],
            "nodes": [{
                "id": "n", "op": "atlas.affine", "level": "l2",
                "args": [{"port": "x", "input": "x"}],
                "params": {"a": factor, "b": 0},
                "outputs": [{"name": "v", "identity": {"unit": "nll", "estimator": "measure.nll"}}]
            }],
            "outputs": [{"id": "out", "node": "n", "port": "v", "quantity": "twice_nll"}]
        }),
    );
    let result = dir.join(format!("{name}.result.json"));
    let output = atlas(&[
        "compute",
        "run",
        computation.to_str().unwrap(),
        "--out",
        result.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{}", combined(&output));
    let value: Value = serde_json::from_str(&std::fs::read_to_string(&result).unwrap()).unwrap();
    // 前置事实：口径确实由图派生，且 lineage 指回 bundle 来源。
    let meta = &value["outputs"][0]["meta"];
    assert_eq!(meta["measurement_context"]["eval_pos"]["positions"][0], json!(position));
    assert!(meta["measurement_context_lineage"]["source_provenance"]["input:x"]["sha256"]
        .as_str()
        .is_some_and(|text| text.starts_with("sha256:")));
    result
}

fn compare(left: &Path, right: &Path, extra: &[&str]) -> Value {
    let mut argv = vec![
        "compute".to_string(),
        "compare".to_string(),
        left.to_str().unwrap().to_string(),
        right.to_str().unwrap().to_string(),
        "--left-output".to_string(),
        "out".to_string(),
        "--right-output".to_string(),
        "out".to_string(),
        "--relation".to_string(),
        "equal_within_tolerance".to_string(),
        "--tolerance".to_string(),
        "1e-6".to_string(),
        "--domain".to_string(),
        "same observation".to_string(),
    ];
    argv.extend(extra.iter().map(|item| item.to_string()));
    let refs: Vec<&str> = argv.iter().map(String::as_str).collect();
    let output = atlas(&refs);
    assert!(output.status.success(), "{}", combined(&output));
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn bundle_derived_results_are_witnesses_and_can_be_compared() {
    let dir = temp_dir("comparison-context-witness");
    let bundle = measure_bundle(&dir, "pos1.json", 1, 4.2, "17ec0c346922df8a32b8fee47a41171e9d6fddd3b46b04f9c3a70d9eb7b14af7");
    let left = result_from_bundle(&dir, "left", &bundle, 2.0, 1);
    let right = result_from_bundle(&dir, "right", &bundle, 2.0, 1);
    let result = compare(&left, &right, &[]);
    assert_eq!(result["relation_outcome"], "approximate_within_tolerance");
    assert_eq!(result["difference"], json!(0.0));
    assert!(result["left"]["context_origin"] == json!("witness"));
    assert!(result["right"]["context_origin"] == json!("witness"));
    // 消费端真的读了 dtype：两侧口径里带着执行器的数值 dtype。
    for side in ["left", "right"] {
        assert_eq!(result[side]["measurement_context"]["source_dtype"], json!("float32"), "{result}");
    }
}

#[test]
fn different_eval_pos_in_results_is_rejected_and_names_the_field() {
    let dir = temp_dir("comparison-context-position");
    let left = result_from_bundle(&dir, "pos0", &measure_bundle(&dir, "b0.json", 0, 4.2, "17ec0c346922df8a32b8fee47a41171e9d6fddd3b46b04f9c3a70d9eb7b14af7"), 2.0, 0);
    let right = result_from_bundle(&dir, "pos1", &measure_bundle(&dir, "b1.json", 1, 5.0, "17ec0c346922df8a32b8fee47a41171e9d6fddd3b46b04f9c3a70d9eb7b14af7"), 2.0, 1);
    let result = compare(&left, &right, &[]);
    assert_eq!(result["relation_outcome"], "incomparable");
    assert!(result.get("difference").is_none(), "{result}");
    assert!(
        result["reason"].as_str().unwrap_or_default().contains("eval_pos"),
        "{result}"
    );
    assert!(result["unexplained"]
        .as_array()
        .unwrap()
        .iter()
        .any(|item| item.as_str().unwrap_or_default().starts_with("eval_pos")));
    // 显式声明「有意改变位置」后才可以相减；其他维度仍须可比。
    let varied = compare(&left, &right, &["--vary-context", "[\"eval_pos\"]"]);
    assert!(
        matches!(
            varied["relation_outcome"].as_str(),
            Some("approximate_within_tolerance") | Some("equivalence_rejected")
        ),
        "{varied}"
    );
    assert!((varied["difference"].as_f64().unwrap() - 1.6).abs() < 1e-12, "{varied}");
    // 位置以外的维度（样本）仍然挡住比较。
    let other = result_from_bundle(&dir, "other", &measure_bundle(&dir, "b2.json", 1, 5.0, "8f14e45fceea167a5a36dedd4bea2543b7abfe1752b7c9d0d5c4c4e0a4b8d5f1"), 2.0, 1);
    let result = compare(&left, &other, &["--vary-context", "[\"eval_pos\"]"]);
    assert_eq!(result["relation_outcome"], "incomparable");
    assert!(result.get("difference").is_none(), "{result}");
}

#[test]
fn hand_filled_result_context_is_a_declaration_not_a_witness() {
    let dir = temp_dir("comparison-context-declared");
    let bundle = measure_bundle(&dir, "pos1.json", 1, 4.2, "17ec0c346922df8a32b8fee47a41171e9d6fddd3b46b04f9c3a70d9eb7b14af7");
    let left = result_from_bundle(&dir, "left", &bundle, 2.0, 1);
    let right = result_from_bundle(&dir, "right", &bundle, 2.0, 1);
    // 上游派生口径 ⇒ 可以比（同一见证）。
    assert_eq!(compare(&left, &right, &[])["relation_outcome"], "approximate_within_tolerance");

    // 手填口径：两份结果写上一模一样的 measurement_context，并抹掉 lineage。
    let mut value: Value = serde_json::from_str(&std::fs::read_to_string(&left).unwrap()).unwrap();
    let filled = json!({
        "eval_pos": {"selection": "explicit", "positions": [1]},
        "samples": [{"index": 0, "token_sha256": "17ec0c346922df8a32b8fee47a41171e9d6fddd3b46b04f9c3a70d9eb7b14af7"}],
        "device": "cpu",
    });
    value["outputs"][0]["meta"]["measurement_context"] = filled.clone();
    value["outputs"][0]["meta"].as_object_mut().unwrap().remove("measurement_context_lineage");
    let declared_left = dir.join("declared_left.result.json");
    write_json(&declared_left, &value);
    let mut value: Value = serde_json::from_str(&std::fs::read_to_string(&right).unwrap()).unwrap();
    value["outputs"][0]["meta"]["measurement_context"] = filled;
    value["outputs"][0]["meta"].as_object_mut().unwrap().remove("measurement_context_lineage");
    let declared_right = dir.join("declared_right.result.json");
    write_json(&declared_right, &value);

    let result = compare(&declared_left, &declared_right, &[]);
    assert_eq!(result["relation_outcome"], "undetermined");
    assert!(result.get("difference").is_none(), "{result}");
    assert!(result["reason"]
        .as_str()
        .unwrap_or_default()
        .contains("不是上游见证"), "{result}");
    assert!(result["left"]["context_origin"] == json!("declared"));
    assert!(result["right"]["context_origin"] == json!("declared"));
    assert!(result["unexplained"]
        .as_array()
        .unwrap()
        .iter()
        .any(|item| item.as_str().unwrap_or_default().starts_with("left.measurement_context")));

    // 一侧见证、一侧手填声明：见证那一侧也不能替声明那一侧作证。
    let mixed = compare(&left, &declared_right, &[]);
    assert_eq!(mixed["relation_outcome"], "undetermined");
    assert!(mixed.get("difference").is_none(), "{mixed}");
    assert!(mixed["left"]["context_origin"] == json!("witness"));
    assert!(mixed["right"]["context_origin"] == json!("declared"));
}

#[test]
fn committed_comparison_schema_documents_the_context_origin() {
    let schema: Value = serde_json::from_str(
        &std::fs::read_to_string(workspace_root().join("schemas/atlas.comparison.schema.json")).unwrap(),
    )
    .unwrap();
    let properties = &schema["definitions"]["ComparisonOperand"]["properties"];
    assert!(properties.get("context_origin").is_some(), "{properties}");
    assert!(schema["definitions"].get("ContextOrigin").is_some());
}
