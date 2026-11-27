//! K42 接入集成测试：`compute.approximation_ratio` 走 Catalog → adapter → atlas-approxratio。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "compute.approximation_ratio",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_approxratio::SCHEMA_APPROXRATIO_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "approx": 3.0, "opt": 2.0}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_approxratio::SCHEMA_APPROXRATIO);
    assert_eq!(output.value["ratio"], 1.5);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "approx": 3.0, "opt": 2.0}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
