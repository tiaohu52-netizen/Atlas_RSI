//! K24 接入集成测试：`compute.ode_stability` 走 Catalog → adapter → atlas-odestab。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不执行 ODE 积分。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "compute.ode_stability",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_odestab::SCHEMA_ODESTAB_REQUEST, value),
        )]),
    )
}

#[test]
fn stability_and_stiffness_are_reported() {
    let result = invoke(json!({
        "stability_coeffs": [1.0, 1.0], "z_real": -1.0, "z_imag": 0.0,
        "lambda_fast": 100.0, "lambda_slow": 1.0, "step_constant": 2.0
    }));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_odestab::SCHEMA_ODESTAB);
    assert_eq!(output.value["status"], "ready");
    assert_eq!(output.value["dahlquist_barrier"], 2);
    assert!(output.value["stability_magnitude"].as_f64().unwrap().abs() < 1e-15);
    assert_eq!(output.value["a_stable_at_point"], true);
    assert_eq!(output.value["stiffness_ratio"], 100.0);
    assert_eq!(output.value["step_limit"], 0.02);
}

#[test]
fn order_conditions_and_instability_are_undetermined() {
    // 2026-11-16 起阶条件已接通：请求阶条件但缺显式表 (A, b, c) / 判满容差时，
    // 如实点名缺哪段（不回退手写阶方程），而不是笼统的「未登记」。
    let result = invoke(json!({"request_order_conditions": true}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined", "{output:#?}");
    let reason = output.value["reason"].as_str().unwrap();
    assert!(reason.contains("order_conditions_inputs_missing"), "{reason}");
    for absent in ["butcher_a", "butcher_b", "butcher_c", "order_tolerance"] {
        assert!(reason.contains(absent), "缺项 `{absent}` 未被点名：{reason}");
    }

    let result = invoke(json!({"stability_coeffs": [1.0, 1.0], "z_real": -3.0, "z_imag": 4.0}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined", "{output:#?}");
}
