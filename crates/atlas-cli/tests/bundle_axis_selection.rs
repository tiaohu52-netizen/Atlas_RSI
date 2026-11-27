//! 按轴钉位取 bundle 观测：worker 交的 L1 读数是多轴张量，选择必须逐轴对上声明。
//!
//! 这条路线存在的理由：`op=measure` 交出的是 `position × feature` 的原始读数（L1），
//! Python 不再折成标量（PY-1）。所以「比较哪一个数」必须由调用方按**产物自己声明的
//! 轴名与标签**钉出来，而不是按下标猜 —— 猜错一个元素就是一个看着像数的假读数。

mod common;

use base64::{engine::general_purpose::STANDARD, Engine};
use common::{atlas, combined, temp_dir, write_json};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// 一份 worker 形状的 L1 读数：秩 2（2 个位置 × 3 个特征），声明了每一维是哪条轴。
fn l1_bundle(dir: &Path, name: &str, values: &[f32]) -> PathBuf {
    let path = dir.join(name);
    let mut bytes = Vec::new();
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    write_json(
        &path,
        &json!({
            "schema": "atlas.bundle/2",
            "key": "measure.readout.nll.logits",
            "kind": "matrix",
            "unit": "scalar",
            "axes": {
                "position": {"name": "position", "labels": [0, 1]},
                "feature": {"name": "feature", "labels": [0, 1, 2]},
            },
            "axis_of_dim": ["position", "feature"],
            "caliber": {
                "estimator": "measure.nll",
                "rowset": "test",
                "n": 1,
                "aggregation": "none",
                "scope": "n/a",
                "extra": {
                    "computes": "nll",
                    "device": "cpu",
                    "source_dtype": "float32",
                    "sample_identity": "sha256:atlas-token-ids-json-v1",
                    "eval_pos": [0],
                    "samples_per_pathway": {"lm_head": [{"index": 0, "token_sha256": "sha256:same"}]},
                    "invocation_per_pathway": {"lm_head": null}
                }
            },
            "provenance": {
                "artifact": "fixture:synth",
                "script": "python3 python/atlas_worker.py --request",
                "model_hash": "sha256:weights:fixture",
                "snapshot_id": "test",
                "created": "2026-11-02T00:00:00+0000"
            },
            "meta": {"pathway": "lm_head", "primary_axis": "position", "ir_level": "l1"},
            "value": {"dtype": "f32", "shape": [2, 3],
                      "data_base64": STANDARD.encode(&bytes)}
        }),
    );
    path
}

fn compare(left: &Path, right: &Path, left_select: &str, extra: &[&str]) -> Value {
    let mut argv = vec![
        "compute".to_string(),
        "compare".to_string(),
        left.to_str().unwrap().to_string(),
        right.to_str().unwrap().to_string(),
        "--left-output".to_string(), "lm_head".to_string(),
        "--right-output".to_string(), "lm_head".to_string(),
        "--left-select".to_string(), left_select.to_string(),
        "--right-select".to_string(), r#"{"position":0,"feature":0}"#.to_string(),
        "--relation".to_string(), "equal_within_tolerance".to_string(),
        "--tolerance".to_string(), "1e-6".to_string(),
        "--domain".to_string(), "same observation".to_string(),
        "--left-witness".to_string(), r#"{"model":"sha256:weights:fixture"}"#.to_string(),
        "--right-witness".to_string(), r#"{"model":"sha256:weights:fixture"}"#.to_string(),
    ];
    argv.extend(extra.iter().map(|item| item.to_string()));
    let output = atlas(&argv.iter().map(String::as_str).collect::<Vec<_>>());
    assert!(output.status.success(), "{}", combined(&output));
    serde_json::from_str(&String::from_utf8_lossy(&output.stdout)).unwrap()
}

fn rejected(left: &Path, right: &Path, select: &str) -> String {
    let output = atlas(&[
        "compute", "compare", left.to_str().unwrap(), right.to_str().unwrap(),
        "--left-output", "lm_head", "--right-output", "lm_head",
        "--left-select", select, "--right-select", select,
        "--relation", "equal_within_tolerance", "--tolerance", "1e-6",
        "--domain", "same observation",
    ]);
    assert_eq!(output.status.code(), Some(2), "应当是用法错：{}", combined(&output));
    combined(&output)
}

#[test]
fn pinned_elements_compare_and_differing_pins_are_incomparable() {
    let dir = temp_dir("axis-select");
    let same = l1_bundle(&dir, "same.json", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let other = l1_bundle(&dir, "other.json", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    let matched = compare(&same, &other, r#"{"position":0,"feature":0}"#, &[]);
    assert_eq!(matched["relation_outcome"], json!("approximate_within_tolerance"));
    assert_eq!(matched["difference"], json!(0.0));
    assert_eq!(matched["left"]["context_origin"], json!("witness"));
    // 钉住的轴进观测口径：两侧都记下来，比较才说得出「比的是哪一个元素」。
    assert_eq!(
        matched["left"]["measurement_context"]["axis_selection"],
        json!({"position": 0, "feature": 0})
    );

    // 同一个量的另一个元素不是同一个观测：不声明条件化就不许相减。
    let moved = compare(&same, &other, r#"{"position":1,"feature":2}"#, &[]);
    assert_eq!(moved["relation_outcome"], json!("incomparable"));
    assert!(moved.get("difference").is_none(), "{moved}");
    assert!(moved["reason"].as_str().unwrap().contains("axis_selection"), "{moved}");

    // 显式声明「就是要对照不同元素」才给差值：position 1 / feature 2 = 6.0 对 1.0。
    let varied = compare(
        &same, &other, r#"{"position":1,"feature":2}"#,
        &["--vary-context", r#"["axis_selection"]"#],
    );
    assert_eq!(varied["relation_outcome"], json!("equivalence_rejected"));
    assert_eq!(varied["difference"], json!(5.0));
}

#[test]
fn a_selection_must_match_the_axes_the_bundle_declares() {
    let dir = temp_dir("axis-select-refuse");
    let left = l1_bundle(&dir, "l.json", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let right = l1_bundle(&dir, "r.json", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    // 少钉一条轴：剩下 3 个元素，选不出「那一个数」。
    assert!(rejected(&left, &right, r#"{"position":0}"#).contains("缺轴"));
    // 多余的轴名：产物没声明过这条轴，不接受「大概是指第一维」。
    assert!(rejected(&left, &right, r#"{"position":0,"feature":0,"layer":0}"#).contains("多余的轴"));
    // 标签不在轴上：报的是这条轴实际有哪些标签，不是「找不到」。
    assert!(rejected(&left, &right, r#"{"position":7,"feature":0}"#).contains("没有标签"));
    // 通路名对不上：`--left-output` 说的必须是这条读数属于的那个通路。
    let output = atlas(&[
        "compute", "compare", left.to_str().unwrap(), right.to_str().unwrap(),
            "--left-output", "model.layers.0", "--right-output", "model.layers.0",
        "--left-select", r#"{"position":0,"feature":0}"#,
        "--right-select", r#"{"position":0,"feature":0}"#,
        "--relation", "equal_within_tolerance", "--tolerance", "1e-6", "--domain", "x",
    ]);
    assert_eq!(output.status.code(), Some(2), "{}", combined(&output));
    assert!(combined(&output).contains("不能按"), "{}", combined(&output));
}

#[test]
fn selecting_without_a_declared_dimension_order_is_refused() {
    let dir = temp_dir("axis-select-no-declaration");
    let left = l1_bundle(&dir, "l.json", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let mut value: Value = serde_json::from_str(&std::fs::read_to_string(&left).unwrap()).unwrap();
    value.as_object_mut().unwrap().remove("axis_of_dim");
    let undeclared = dir.join("undeclared.json");
    write_json(&undeclared, &value);

    // 旧产物没声明每一维是哪条轴：按标签数配对在秩 ≥ 2 上不够用，不猜。
    assert!(rejected(&undeclared, &left, r#"{"position":0,"feature":0}"#).contains("axis_of_dim"));
}

#[test]
fn select_on_a_non_bundle_operand_is_a_usage_error() {
    let dir = temp_dir("axis-select-not-a-bundle");
    let not_a_bundle = dir.join("result.json");
    write_json(&not_a_bundle, &json!({"schema": "atlas.computation_result/2"}));
    let output = atlas(&[
        "compute", "compare", not_a_bundle.to_str().unwrap(), not_a_bundle.to_str().unwrap(),
        "--left-output", "out", "--right-output", "out",
        "--left-select", r#"{"position":0,"feature":0}"#,
        "--relation", "equal_within_tolerance", "--tolerance", "1e-6", "--domain", "x",
    ]);
    assert_eq!(output.status.code(), Some(2), "{}", combined(&output));
    assert!(combined(&output).contains("不是 atlas.bundle/2"), "{}", combined(&output));
}

/// 契约里声明的维序如果与标签数矛盾，选择这一侧必须被闸门拦住（不让选错元素）。
#[test]
fn an_inverted_dimension_order_never_reaches_the_comparison() {
    let dir = temp_dir("axis-select-inverted");
    let mut value = serde_json::from_str::<Value>(
        &std::fs::read_to_string(l1_bundle(&dir, "l.json", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])).unwrap(),
    )
    .unwrap();
    value["axis_of_dim"] = json!(["feature", "position"]);
    let inverted = dir.join("inverted.json");
    write_json(&inverted, &value);
    let right = l1_bundle(&dir, "r.json", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let output = atlas(&[
        "compute", "compare", inverted.to_str().unwrap(), right.to_str().unwrap(),
        "--left-output", "lm_head", "--right-output", "lm_head",
        "--left-select", r#"{"position":0,"feature":0}"#,
        "--right-select", r#"{"position":0,"feature":0}"#,
        "--relation", "equal_within_tolerance", "--tolerance", "1e-6", "--domain", "x",
    ]);
    let text = combined(&output);
    assert!(!output.status.success(), "{text}");
    assert!(text.contains("未通过校验"), "矛盾维序应在契约闸就被拒，而不是被解成某个元素：{text}");
}

/// 旧的 module 轴一维读数仍然是合法入口（PROTOCOL §1.4 记的历史形式）。
#[test]
fn the_module_axis_reading_still_selects_by_label() {
    let dir = temp_dir("axis-select-module");
    let path = dir.join("module.json");
    write_json(
        &path,
        &json!({
            "schema": "atlas.bundle/2",
            "key": "measure.readout.nll",
            "kind": "vector",
            "unit": "nll",
            "axes": {"module": {"name": "module", "labels": ["lm_head", "model.layers.0"]}},
            "axis_of_dim": ["module"],
            "caliber": {"estimator": "measure.nll", "rowset": "test", "n": 1,
                        "aggregation": "mean_over_rows", "scope": "n/a",
                        "extra": {"computes": "nll", "device": "cpu", "source_dtype": "float32",
                                  "sample_identity": "sha256:atlas-token-ids-json-v1",
                                  "eval_pos": [0],
                                  "samples_per_pathway": {"lm_head": [{"index": 0, "token_sha256": "sha256:same"}]},
                                  "invocation_per_pathway": {"lm_head": null}}},
            "provenance": {"artifact": "fixture:synth", "script": "atlas_worker --request",
                           "model_hash": "sha256:weights:fixture", "snapshot_id": "test",
                           "created": "2026-11-02T00:00:00+0000"},
            "meta": {"primary_axis": "module"},
            "value": {"dtype": "f64", "shape": [2], "data_base64": STANDARD.encode(
                [1.0f64.to_le_bytes(), 9.0f64.to_le_bytes()].concat())}
        }),
    );
    let output = atlas(&[
        "compute", "compare", path.to_str().unwrap(), path.to_str().unwrap(),
            "--left-output", "lm_head", "--right-output", "lm_head",
        "--relation", "equal_within_tolerance", "--tolerance", "1e-9",
        "--domain", "module axis reading",
        "--left-witness", r#"{"model":"sha256:weights:fixture"}"#,
        "--right-witness", r#"{"model":"sha256:weights:fixture"}"#,
    ]);
    assert!(output.status.success(), "{}", combined(&output));
    let value: Value = serde_json::from_str(&String::from_utf8_lossy(&output.stdout)).unwrap();
    assert_eq!(value["relation_outcome"], json!("approximate_within_tolerance"), "{value}");
    assert_eq!(value["difference"], json!(0.0));
}

/// 同一份 bundle 走 `compute run`：select 的结果进结果产物的口径，可复算。
#[test]
fn a_pinned_observation_flows_into_compute_run() {
    let dir = temp_dir("axis-select-materialize");
    let bundle = l1_bundle(&dir, "b.json", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let computation = dir.join("graph.json");
    let pinned = json!({
            "schema": "atlas.computation/2",
            "id": "observation.pinned",
            "inputs": [{
                "id": "x", "role": "artifact",
                "meta": {"bundle_observation": {
                    "path": bundle.to_str().unwrap(),
                    "module": "lm_head",
                    "select": {"position": 1, "feature": 2},
                    "model_witness": "sha256:weights:fixture"
                }}
            }],
            "nodes": [{
                "id": "n", "op": "atlas.affine", "level": "l2",
                "args": [{"port": "x", "input": "x"}], "params": {"a": 2, "b": 0},
                "outputs": [{"name": "v", "identity": {"unit": "scalar", "estimator": "measure.nll"}}]
            }],
            "outputs": [{"id": "out", "node": "n", "port": "v", "quantity": "twice_element"}]
    });
    write_json(&computation, &pinned);
    let result = dir.join("result.json");
    let output = atlas(&[
        "compute", "run", computation.to_str().unwrap(), "--out", result.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{}", combined(&output));
    let value: Value = serde_json::from_str(&std::fs::read_to_string(&result).unwrap()).unwrap();
    // 行主序：position 1 / feature 2 是第 5 个元素 = 6.0，翻倍 12.0。
    assert_eq!(value["outputs"][0]["value"], json!(12.0), "{value}");
    assert_eq!(
        value["outputs"][0]["meta"]["measurement_context"]["axis_selection"],
        json!({"position": 1, "feature": 2}), "{value}"
    );
    // 来源记录里带着 select：lineage 指回「哪一份 bundle、钉了哪一组标签」。
    assert_eq!(
        value["outputs"][0]["meta"]["measurement_context_lineage"]["source_provenance"]
            ["input:x"]["select"],
        json!({"position": 1, "feature": 2}), "{value}"
    );

    // 声明的内联值与 bundle 里的数冲突 ⇒ 拒绝求值，不静默覆盖任何一侧。
    let mut conflicting = pinned.clone();
    conflicting["inputs"][0]["value"] = json!(-999.0);
    conflicting["inputs"][0]["unit"] = json!("scalar");
    let bad = dir.join("conflicting.computation.json");
    write_json(&bad, &conflicting);
    let output = atlas(&["compute", "run", bad.to_str().unwrap()]);
    assert!(!output.status.success(), "{}", combined(&output));
    assert!(combined(&output).contains("冲突"), "{}", combined(&output));
}

/// 摘要对不上就是换了文件：在选择发生之前就拒掉。
#[test]
fn a_stale_digest_is_refused_before_selection() {
    let dir = temp_dir("axis-select-digest");
    let bundle = l1_bundle(&dir, "b.json", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let computation = dir.join("graph.json");
    write_json(
        &computation,
        &json!({
            "schema": "atlas.computation/2",
            "id": "observation.digest",
            "inputs": [{
                "id": "x", "role": "artifact",
                "meta": {"bundle_observation": {
                    "path": bundle.to_str().unwrap(), "module": "lm_head",
                    "select": {"position": 0, "feature": 0},
                    "source_sha256": "sha256:wrong"}}
            }],
            "nodes": [{
                "id": "n", "op": "atlas.affine", "level": "l2",
                "args": [{"port": "x", "input": "x"}], "params": {"a": 2, "b": 0},
                "outputs": [{"name": "v", "identity": {"unit": "scalar", "estimator": "measure.nll"}}]
            }],
            "outputs": [{"id": "out", "node": "n", "port": "v", "quantity": "twice_element"}]
        }),
    );
    let output = atlas(&["compute", "run", computation.to_str().unwrap()]);
    assert!(!output.status.success(), "{}", combined(&output));
    assert!(combined(&output).contains("摘要不匹配"), "{}", combined(&output));
}

/// 一份 logits bundle（秩 2）加一份 target bundle（`i64` 词表下标）。
fn nll_pair(dir: &Path, tag: &str, logits: &[f32], targets: &[i64]) -> (PathBuf, PathBuf) {
    let mut bytes = Vec::new();
    for value in logits {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let mut index_bytes = Vec::new();
    for value in targets {
        index_bytes.extend_from_slice(&value.to_le_bytes());
    }
    let sample = format!("sha256:sample-{tag}");
    let rows = (logits.len() / 3) as u64;
    let positions: Vec<u64> = (0..rows).collect();
    let make = |name: &str, dtype: &str, shape: Vec<u64>, blob: Vec<u8>, unit: &str| -> PathBuf {
        let axis_labels: Vec<u64> = (0..shape[0]).collect();
        let path = dir.join(format!("{tag}.{name}.json"));
        write_json(
            &path,
            &json!({
                "schema": "atlas.bundle/2",
                "key": format!("measure.readout.nll.{name}{tag}"),
                "kind": if shape.len() > 1 { "matrix" } else { "vector" },
                "unit": unit,
                "axes": if shape.len() > 1 {
                    json!({"position": {"name": "position", "labels": axis_labels},
                           "feature": {"name": "feature", "labels": [0, 1, 2]}})
                } else {
                    json!({"position": {"name": "position", "labels": axis_labels}})
                },
                "axis_of_dim": if shape.len() > 1 { json!(["position", "feature"]) } else { json!(["position"]) },
                "caliber": {"estimator": "measure.nll", "rowset": "test", "n": 1,
                            "aggregation": "none", "scope": "n/a",
                            "extra": {"computes": "nll", "quantity": "readout.nll", "device": "cpu",
                                      "source_dtype": "float32",
                                      "sample_identity": "sha256:atlas-token-ids-json-v1",
                                      "eval_pos": positions,
                                      "samples_per_pathway": {"lm_head": [{"index": 0, "token_sha256": sample}]},
                                      "invocation_per_pathway": {"lm_head": null}}},
                "provenance": {"artifact": "fixture:synth", "script": "atlas_worker --request",
                               "model_hash": "sha256:weights:fixture", "snapshot_id": "test",
                               "created": "2026-11-02T00:00:00+0000"},
                "meta": {"pathway": "lm_head", "primary_axis": "position", "reading": name, "ir_level": "l1"},
                "value": {"dtype": dtype, "shape": shape, "data_base64": STANDARD.encode(&blob)}
            }),
        );
        path
    };
    (
        make("logits", "f32", vec![rows, 3], bytes, "scalar"),
        make("target", "i64", vec![targets.len() as u64], index_bytes, "index"),
    )
}

/// `bind=tensor`：整份 L1 读数进计算图，折叠由分发生成公式做（Python 不再折第二遍）。
///
/// 这里同时钉住三件事：`i64` 的下标能解码、秩 2 的行主序嵌套正确、
/// 以及**多输入折叠的 `quantity` 面靠声明而不是靠 bundle key**（两份 bundle 的 key 不同，
/// 量名相同 ⇒ 比较层才谈得上可比）。
#[test]
fn whole_readings_fold_into_the_distributed_formula() {
    let dir = temp_dir("bind-tensor-fold");
    let (logits, targets) = nll_pair(&dir, "a", &[2.0, 1.0, 0.0, 0.0, 0.0, 3.0], &[0, 2]);
    let computation = dir.join("fold.json");
    write_json(
        &computation,
        &json!({
            "schema": "atlas.computation/2",
            "id": "fold.tensor",
            "objects": [{"id": "M", "kind": "model", "identity": {"architecture": "unspecified"}, "visibility": "white"}],
            "inputs": [
                {"id": "logits", "role": "readout", "meta": {"bundle_observation": {
                    "path": logits.to_str().unwrap(), "module": "lm_head", "bind": "tensor",
                    "model_witness": "sha256:weights:fixture"}}},
                {"id": "target", "role": "readout", "meta": {"bundle_observation": {
                    "path": targets.to_str().unwrap(), "module": "lm_head", "bind": "tensor",
                    "model_witness": "sha256:weights:fixture"}}}
            ],
            "nodes": [{"id": "fold", "op": "atlas.nll_mean", "level": "l2",
                       "args": [{"port": "logits", "input": "logits"},
                                {"port": "target", "input": "target"}],
                       // 端口单位取自公式声明：`nll_mean -> nll`（无量纲结果打具名标签）。
                       // 写成 scalar 会被 `graph.unit_equality` 拒 —— 这条测试就是那条闸的证据。
                       "outputs": [{"name": "v", "identity": {"unit": "nll",
                                                              "estimator": "atlas.nll_mean", "model": "M"}}]}],
            "outputs": [{"id": "out", "node": "fold", "port": "v", "quantity": "readout.nll"}]
        }),
    );
    let result = dir.join("result.json");
    let output = atlas(&["compute", "run", computation.to_str().unwrap(), "--out", result.to_str().unwrap()]);
    assert!(output.status.success(), "{}", combined(&output));
    let value: Value = serde_json::from_str(&std::fs::read_to_string(&result).unwrap()).unwrap();
    // 手算参照：log_softmax([2,1,0]) 取第 0 个 = log(1+e^-1+e^-2) ≈ 0.407605…
    //           log_softmax([0,0,3]) 取第 2 个 = log(e^-3+e^-3+1) ≈ 0.099587…的补数
    let expected = (-(0f64 - (1f64 + (-1f64).exp() + (-2f64).exp()).ln())
        + -(0f64 - ((-3f64).exp() * 2.0 + 1.0).ln())) / 2.0;
    assert!(
        (value["outputs"][0]["value"].as_f64().unwrap() - expected).abs() < 1e-12,
        "期望 {expected}，收到 {}", value["outputs"][0]["value"]
    );
    let context = &value["outputs"][0]["meta"]["measurement_context"];
    assert_eq!(context["quantity"], json!("readout.nll"), "量名来自声明，不是 bundle key");
    assert_eq!(
        value["outputs"][0]["unit"],
        json!("nll"),
        "结果回执里的单位必须是公式声明的产出单位，不是端口边上的 scalar"
    );
    assert_eq!(context["eval_pos"], json!({"selection": "explicit", "positions": [0, 1]}));
    assert_eq!(context["aggregation"], json!("none"), "L1 读数没有聚合，折叠在公式里");
    // 整份读数的形状与来源一起留在 lineage 里，可复算。
    let lineage = &value["outputs"][0]["meta"]["measurement_context_lineage"]["source_provenance"];
    assert_eq!(lineage["input:logits"]["bind"], json!("tensor"));
    assert_eq!(lineage["input:logits"]["shape"], json!([2, 3]));
    assert_eq!(lineage["input:target"]["shape"], json!([2]));
}

/// `i64` 的下标只作为 gather 用；非整数 dtype 仍然不猜。
#[test]
fn an_unknown_dtype_is_refused_rather_than_guessed() {
    let dir = temp_dir("bind-tensor-dtype");
    let (logits, _) = nll_pair(&dir, "u", &[1.0, 2.0, 3.0], &[0]);
    let mut value = serde_json::from_str::<Value>(&std::fs::read_to_string(&logits).unwrap()).unwrap();
    value["value"]["dtype"] = json!("bf16");
    let path = dir.join("bf16.json");
    write_json(&path, &value);
    let computation = dir.join("graph.json");
    write_json(
        &computation,
        &json!({
            "schema": "atlas.computation/2", "id": "fold.unknown",
            "inputs": [{"id": "logits", "role": "readout", "meta": {"bundle_observation": {
                "path": path.to_str().unwrap(), "module": "lm_head", "bind": "tensor"}}}],
            "nodes": [{"id": "n", "op": "atlas.estimator_mean", "level": "l2",
                       "args": [{"port": "x", "input": "logits"}],
                       "outputs": [{"name": "v", "identity": {"unit": "scalar", "estimator": "atlas.estimator_mean"}}]}],
            "outputs": [{"id": "out", "node": "n", "port": "v", "quantity": "mean.logit"}]
        }),
    );
    let output = atlas(&["compute", "run", computation.to_str().unwrap()]);
    assert!(!output.status.success(), "{}", combined(&output));
    assert!(combined(&output).contains("不能解码"), "{}", combined(&output));
}
