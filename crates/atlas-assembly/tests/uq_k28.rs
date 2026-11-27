//! K28 接入集成测试：`uncertainty.{pce,sobol,morris}` 走 Catalog → adapter → atlas-uq。
//!
//! 断言的是 K28 demo 的闭式对照值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不执行前向。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(operation: &str, value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        operation,
        &BTreeMap::from([("request".into(), direct(
            match operation {
                "uncertainty.pce" => atlas_uq::SCHEMA_PCE_REQUEST,
                "uncertainty.sobol" => atlas_uq::SCHEMA_SOBOL_REQUEST,
                _ => atlas_uq::SCHEMA_MORRIS_REQUEST,
            },
            value,
        ))]),
    )
}

fn poly_x2_x3() -> Value {
    json!({"terms": [[[2, 0], 1.0], [[0, 3], 1.0]]})
}

fn inputs() -> Value {
    json!([
        {"name": "x1", "family": "uniform", "lo": -1.0, "hi": 1.0},
        {"name": "x2", "family": "uniform", "lo": -1.0, "hi": 1.0}
    ])
}

#[test]
fn pce_matches_closed_form() {
    let result = invoke(
        "uncertainty.pce",
        json!({"function": poly_x2_x3(), "inputs": inputs(), "degree": 3,
               "quadrature_nodes": 8, "zero_tol": 1e-12}),
    );
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_uq::SCHEMA_PCE_EXPANSION);
    assert_eq!(output.value["status"], "ready", "{output:#?}");
    assert!((output.value["variance"].as_f64().unwrap() - 73.0 / 315.0).abs() < 1e-12);
}

#[test]
fn sobol_matches_closed_form() {
    let result = invoke(
        "uncertainty.sobol",
        json!({"function": poly_x2_x3(), "inputs": inputs(), "degree": 3,
               "quadrature_nodes": 8, "zero_tol": 1e-12}),
    );
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_uq::SCHEMA_SOBOL_INDICES);
    assert_eq!(output.value["status"], "ready", "{output:#?}");
    assert!((output.value["s_main"][0]["value"].as_f64().unwrap() - 28.0 / 73.0).abs() < 1e-12);
    assert!((output.value["s_main"][1]["value"].as_f64().unwrap() - 45.0 / 73.0).abs() < 1e-12);
    assert!((output.value["s_total"][0]["value"].as_f64().unwrap() - 28.0 / 73.0).abs() < 1e-12);
    assert!((output.value["sum_check"].as_f64().unwrap() - 1.0).abs() < 1e-12);
}

#[test]
fn morris_matches_closed_form() {
    // f = x1 + x2 ⇒ EE 恒为 1 ⇒ μ* = 1, σ = 0。
    let result = invoke(
        "uncertainty.morris",
        json!({"function": {"terms": [[[1, 0], 1.0], [[0, 1], 1.0]]},
               "inputs": inputs(), "delta": 0.5, "n_base_points": 8, "seed": 20261107}),
    );
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_uq::SCHEMA_MORRIS_SCREENING);
    assert_eq!(output.value["status"], "ready", "{output:#?}");
    for entry in output.value["mu_star"].as_array().unwrap() {
        assert!((entry["value"].as_f64().unwrap() - 1.0).abs() < 1e-12, "{entry}");
    }
    for entry in output.value["sigma"].as_array().unwrap() {
        assert!(entry["value"].as_f64().unwrap().abs() < 1e-12, "{entry}");
    }
}

#[test]
fn honest_status_paths() {
    // 非均匀分布族 ⇒ undetermined（不硬编码）。
    let result = invoke(
        "uncertainty.pce",
        json!({"function": poly_x2_x3(),
               "inputs": [{"name": "x1", "family": "gaussian", "lo": -1.0, "hi": 1.0}],
               "degree": 2, "quadrature_nodes": 8, "zero_tol": 1e-12}),
    );
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert_eq!(result.issues[0].code, "uncertainty_undetermined");

    // 零方差 ⇒ undetermined。
    let result = invoke(
        "uncertainty.pce",
        json!({"function": {"terms": [[[0, 0], 1.0]]}, "inputs": inputs(),
               "degree": 2, "quadrature_nodes": 8, "zero_tol": 1e-12}),
    );
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues[0].message.contains("vanishing_variance"));
}
