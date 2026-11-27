//! K87 接入集成测试：`optimizer.stationary_point_bound` 走 Catalog → adapter → atlas-stationary。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "optimizer.stationary_point_bound",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_stationary::SCHEMA_STATIONARY_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "epsilon": 0.01, "convex": true}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_stationary::SCHEMA_STATIONARY);
    assert_eq!(output.value["stationary_bound"], 100.0);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "epsilon": 0.01, "convex": true}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
