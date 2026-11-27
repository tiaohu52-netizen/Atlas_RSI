//! K79 接入集成测试：`attention.quantized_training` 走 Catalog → adapter → atlas-qtrain。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "attention.quantized_training",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_qtrain::SCHEMA_QTRAIN_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "step": 0.1, "variance": 2.0}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_qtrain::SCHEMA_QTRAIN);
    // step² 的浮点计算对 step=0.1 得 0.010000000000000002；按绝对误差判定。
    assert!((output.value["gradient_bias"].as_f64().unwrap() - 0.01).abs() < 1e-15);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "step": 0.1, "variance": 2.0}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
