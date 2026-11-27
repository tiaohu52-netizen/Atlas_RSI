//! K23 接入集成测试：`numeric.verified_bound` 走 Catalog → adapter → atlas-verified。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不执行区间验证。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "numeric.verified_bound",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_verified::SCHEMA_VERIFIED_REQUEST, value),
        )]),
    )
}

#[test]
fn backward_error_and_verdict() {
    let result = invoke(
        json!({"residual_norm": 0.5, "a_norm": 2.0, "x_norm": 3.0, "b_norm": 4.0}),
    );
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_verified::SCHEMA_VERIFIED);
    assert_eq!(output.value["status"], "ready");
    assert_eq!(output.value["backward_error"], 0.05);
    assert_eq!(output.value["verified"], true);
    assert_eq!(output.value["existence_uniqueness"], "needs_interval_kernel");
}

#[test]
fn unverified_is_undetermined() {
    let result = invoke(
        json!({"residual_norm": 20.0, "a_norm": 2.0, "x_norm": 3.0, "b_norm": 4.0}),
    );
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined", "{output:#?}");
    assert_eq!(output.value["verified"], false);
}
