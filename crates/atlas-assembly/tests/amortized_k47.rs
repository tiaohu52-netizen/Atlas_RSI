//! K47 接入集成测试：`compute.amortized_analysis` 走 Catalog → adapter → atlas-amortized。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "compute.amortized_analysis",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_amortized::SCHEMA_AMORTIZED_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 4, "costs_sum": 10.0}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_amortized::SCHEMA_AMORTIZED);
    assert_eq!(output.value["aggregate_amortized"], 2.5);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "costs_sum": 10.0}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
