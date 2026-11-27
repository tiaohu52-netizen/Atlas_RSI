//! K37 接入集成测试：`uncertainty.regularization_error` 走 Catalog → adapter → atlas-invreg。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不求解反问题。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "uncertainty.regularization_error",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_invreg::SCHEMA_INVREG_REQUEST, value),
        )]),
    )
}

#[test]
fn bias_variance_decomposition_is_reported() {
    let result = invoke(
        json!({"lambda": 0.01, "source_exponent": 1.0, "noise_variance": 0.001}),
    );
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_invreg::SCHEMA_INVREG);
    assert_eq!(output.value["status"], "ready");
    assert!((output.value["bias"].as_f64().unwrap() - 0.01).abs() < 1e-15);
    assert!((output.value["total_error"].as_f64().unwrap() - 0.0011).abs() < 1e-15);
}

#[test]
fn optimal_parameter_request_is_undetermined() {
    let result = invoke(json!({"request_optimal_parameter": true}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined", "{output:#?}");
}
