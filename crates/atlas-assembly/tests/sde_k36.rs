//! K36 接入集成测试：`numeric.sde_convergence` 走 Catalog → adapter → atlas-sde。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不执行 SDE 积分。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "numeric.sde_convergence",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_sde::SCHEMA_SDE_REQUEST, value),
        )]),
    )
}

#[test]
fn sde_orders_and_stability_are_reported() {
    let result = invoke(json!({"lambda": -2.0, "mu": 0.1, "dt": 0.5}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_sde::SCHEMA_SDE);
    assert_eq!(output.value["status"], "ready");
    assert_eq!(output.value["em_strong_order"], 0.5);
    assert_eq!(output.value["em_weak_order"], 1.0);
    assert_eq!(output.value["milstein_strong_order"], 1.0);
    assert!((output.value["mean_square_factor"].as_f64().unwrap() - 0.005).abs() < 1e-15);
    assert_eq!(output.value["mean_square_stable"], true);
}

#[test]
fn talay_tubaro_request_is_undetermined() {
    let result = invoke(json!({"request_talay_tubaro": true}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined", "{output:#?}");
}
