//! K33 接入集成测试：`uncertainty.covariance_shrinkage` 走 Catalog → adapter → atlas-covshrink。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不构造协方差矩阵。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "uncertainty.covariance_shrinkage",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_covshrink::SCHEMA_COVSHRINK_REQUEST, value),
        )]),
    )
}

#[test]
fn shrinkage_and_reference_are_reported() {
    let result = invoke(
        json!({"variance_sum": 1.0, "diff_sq_sum": 4.0, "p": 100, "n": 100}),
    );
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_covshrink::SCHEMA_COVSHRINK);
    assert_eq!(output.value["status"], "ready");
    assert_eq!(output.value["shrinkage_intensity"], 0.25);
    assert_eq!(output.value["mp_upper_edge"], 4.0);
}

#[test]
fn nonlinear_request_is_undetermined() {
    let result = invoke(json!({"request_nonlinear": true}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined", "{output:#?}");
}
