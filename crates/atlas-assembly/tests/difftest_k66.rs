//! K66 接入集成测试：`numeric.differential_testing_power` 走 Catalog → adapter → atlas-difftest。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "numeric.differential_testing_power",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_difftest::SCHEMA_DIFFTEST_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "delta": 1e-7, "p": 0.35}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_difftest::SCHEMA_DIFFTEST);
    assert_eq!(output.value["sample_size"], 20.0 * (10.0f64).ln());}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "delta": 1e-7, "p": 0.35}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
