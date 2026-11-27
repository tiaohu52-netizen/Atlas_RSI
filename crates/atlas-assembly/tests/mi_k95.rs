//! K95 接入集成测试：`learning.mutual_information` 走 Catalog → adapter → atlas-mi。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "learning.mutual_information",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_mi::SCHEMA_MI_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "x_bins": 4, "y_bins": 5, "samples": 100}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_mi::SCHEMA_MI);
    assert_eq!(output.value["miller_madow_bias"], 0.2);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "x_bins": 4, "y_bins": 5, "samples": 100}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
