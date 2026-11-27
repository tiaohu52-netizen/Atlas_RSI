//! K76 接入集成测试：`attention.random_feature_attention` 走 Catalog → adapter → atlas-rff。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "attention.random_feature_attention",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_rff::SCHEMA_RFF_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "features": 16}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_rff::SCHEMA_RFF);
    assert_eq!(output.value["error_bound"], 0.25);}

#[test]
fn honest_path_is_undetermined() {
    // `n = 0` 是规模缺失，validate 产出 Undetermined（不是补 0）。
    let result = invoke(json!({"n": 0, "features": 16}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
