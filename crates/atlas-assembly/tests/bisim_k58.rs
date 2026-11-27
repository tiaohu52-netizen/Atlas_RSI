//! K58 接入集成测试：`structure.bisimulation` 走 Catalog → adapter → atlas-bisim。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "structure.bisimulation",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_bisim::SCHEMA_BISIM_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "states": 16, "transitions": 8}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_bisim::SCHEMA_BISIM);
    assert_eq!(output.value["refinement_complexity"], 8.0 * 16.0f64.ln());}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "states": 16, "transitions": 8}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
