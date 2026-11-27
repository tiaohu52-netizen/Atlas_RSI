//! K69 接入集成测试：`routestat.moe_load` 走 Catalog → adapter → atlas-moe，
//! 并且产物投影**直接喂进**既有的 `routestat.report`（K69 的主消费边 E-K69a）。
//!
//! 断言的是 kernel.md §8 的手算值与三态语义，不复用被测内核。
//! 本测试不读任何 router 权重 payload、不加载模型、不执行前向。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue {
        schema: schema.into(),
        value,
    }
}

fn invoke(body: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "routestat.moe_load",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_moe::SCHEMA_MOE_LOAD_REQUEST, body),
        )]),
    )
}

fn loads_body() -> Value {
    json!({
        "loads": [6.0, 4.0, 4.0, 2.0],
        "n_experts": 4,
        "n_tokens": 8,
        "top_k": 2,
        "capacity_factor": 1.0,
        "capacity_convention": "per_expert_real",
        "load_weighting": "count"
    })
}

#[test]
fn moe_load_matches_kernel_hand_values() {
    let result = invoke(loads_body());
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_moe::SCHEMA_MOE_LOAD);
    assert_eq!(output.value["status"], "ready", "{output:#?}");
    assert_eq!(output.value["loads"], json!([6.0, 4.0, 4.0, 2.0]));
    // c* = 4·6/16 = 1.5。
    assert!((output.value["min_zero_drop_capacity"].as_f64().unwrap() - 1.5).abs() < 1e-15);
    // δ(c=1, C=4) = (6−4)/16 = 0.125。
    assert!((output.value["drop_rate"].as_f64().unwrap() - 0.125).abs() < 1e-15);
    assert_eq!(output.value["capacity"], 4.0);
    assert_eq!(output.value["dropped_assignments"], 2.0);
    // CV = sqrt(4·(0.375²+0.25²+0.25²+0.125²)−1)。
    let sum_sq = 0.375f64 * 0.375 + 0.25 * 0.25 + 0.25 * 0.25 + 0.125 * 0.125;
    let cv = (4.0 * sum_sq - 1.0).max(0.0).sqrt();
    assert!((output.value["load_cv"].as_f64().unwrap() - cv).abs() < 1e-15);
    // iid-null：CV_null = sqrt((4−2)/(8·2)) = sqrt(0.125)。
    assert!((output.value["null_cv"].as_f64().unwrap() - 0.125f64.sqrt()).abs() < 1e-15);
    // iid-null：E[δ(c=1)] = 0.13671875（kernel.md §8）。
    assert!(
        (output.value["null_drop_expectation"].as_f64().unwrap() - 0.13671875).abs() < 1e-15,
        "{}",
        output.value["null_drop_expectation"]
    );
}

#[test]
fn projection_feeds_the_existing_routestat_report() {
    // E-K69a：K69 产的 `usage` 直方图直接喂进既有 `routestat.report`，无需适配层。
    let result = invoke(loads_body());
    let projection = result.output.unwrap().value["routestat_projection"].clone();
    assert_eq!(projection["schema"], "atlas.routestat_snapshot/1");
    let report = Catalog::discover().invoke(
        "routestat.report",
        &BTreeMap::from([(
            "snapshot".into(),
            direct(atlas_routestat::SCHEMA_SNAPSHOT, projection),
        )],
    ),
    );
    assert_eq!(report.status, ResultStatus::Ready, "{report:#?}");
    let output = report.output.unwrap();
    assert_eq!(output.schema, atlas_routestat::SCHEMA_REPORT);
    let layer = &output.value["per_layer"][0];
    // routestat 的 load_cv 与 K69 的 CV 是同一个公式（kernel.md 恒等式 1.5）。
    let sum_sq = 0.375f64 * 0.375 + 0.25 * 0.25 + 0.25 * 0.25 + 0.125 * 0.125;
    let cv = (4.0 * sum_sq - 1.0).max(0.0).sqrt();
    assert!((layer["load_cv"].as_f64().unwrap() - cv).abs() < 1e-15);
    assert_eq!(layer["dead_experts"], 0);
    assert_eq!(layer["n_experts"], 4);
}

#[test]
fn logits_path_is_temperature_invariant() {
    // 恒等式 1.4：负载只依赖逐行序。
    let plain = invoke(json!({
        "logits": [[1.0, 2.0, 3.0], [0.0, 5.0, 1.0]],
        "top_k": 2, "capacity_factor": 1.0,
        "capacity_convention": "per_expert_real", "load_weighting": "count"
    }));
    let scaled = invoke(json!({
        "logits": [[4.5, 8.0, 11.5], [-1.5, 14.0, 2.5]],
        "top_k": 2, "capacity_factor": 1.0,
        "capacity_convention": "per_expert_real", "load_weighting": "count"
    }));
    assert_eq!(plain.status, ResultStatus::Ready, "{plain:#?}");
    assert_eq!(scaled.status, ResultStatus::Ready, "{scaled:#?}");
    assert_eq!(
        plain.output.unwrap().value["loads"],
        scaled.output.unwrap().value["loads"]
    );
}

#[test]
fn missing_declarations_are_not_defaulted() {
    // 缺容量约定 ⇒ missing（不得默认 per_expert）。
    let mut body = loads_body();
    body["capacity_convention"] = Value::Null;
    let result = invoke(body);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "missing", "{output:#?}");
    assert!(output.value["reason"].as_str().unwrap().contains("capacity_convention"));
    assert!(output.value["drop_rate"].is_null());

    // 缺负载加权 ⇒ missing。
    let mut body = loads_body();
    body["load_weighting"] = Value::Null;
    let result = invoke(body);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "missing");
    assert!(output.value["reason"].as_str().unwrap().contains("load_weighting"));
}

#[test]
fn token_level_drop_is_a_negative_result_not_a_missing_input() {
    let result = invoke(loads_body());
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "ready", "负结果不把整体读数降级");
    assert!(output.value["token_level_drop_rate"].is_null());
    assert!(
        output.value["token_level_drop_reason"]
            .as_str()
            .unwrap()
            .contains("token_level_drop_underdetermined")
    );
}

#[test]
fn aux_loss_reference_is_not_a_lower_bound() {
    // kernel.md §4.1 构造：T=3,E=8,k=6 ⇒ aux < α·k。
    let result = invoke(json!({
        "logits": [
            [0.0, 0.0, 0.0, 0.0, 0.0, 10.0, -10.0, -10.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, -10.0, -10.0, 10.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, -10.0, 10.0, -10.0]
        ],
        "top_k": 6, "alpha": 0.1, "capacity_factor": 1.0,
        "capacity_convention": "per_expert_real", "load_weighting": "count"
    }));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    let aux = output.value["aux_loss"].as_f64().unwrap();
    let reference = output.value["aux_loss_uniform_reference"].as_f64().unwrap();
    assert!((reference - 0.6).abs() < 1e-15, "{reference}");
    assert!(aux < reference, "α·k 不是下界：{aux} vs {reference}");
}

#[test]
fn unknown_fields_and_targets_are_honest() {
    // 未知方法字段 ⇒ Missing。
    let mut body = loads_body();
    body["n_experts"] = Value::Null;
    let result = invoke(body);
    assert_eq!(result.status, ResultStatus::NeedsInput, "{result:#?}");
    assert_eq!(result.issues[0].code, "moe_input_missing");

    // 真实权重矩阵目标 ⇒ needs_backend。
    let mut body = loads_body();
    body["target"] = json!("real_weights");
    let result = invoke(body);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "needs_backend", "{output:#?}");
    assert!(output.value["reason"].as_str().unwrap().contains("logits_unmeasured"));
}
