//! K51 接入集成测试：`compute.approximate_counting` 走 Catalog → adapter → atlas-appcount。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "compute.approximate_counting",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_appcount::SCHEMA_APPCOUNT_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "epsilon": 0.5, "delta": 0.002}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_appcount::SCHEMA_APPCOUNT);
    assert_eq!(output.value["sample_size"], 2000.0);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "epsilon": 0.5, "delta": 0.002}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
