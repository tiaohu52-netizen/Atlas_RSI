//! K52 接入集成测试：`analysis.abstract_interpretation` 走 Catalog → adapter → atlas-analysis。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "analysis.abstract_interpretation",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_analysis::SCHEMA_ANALYSIS_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "states": 10, "transitions": 4}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_analysis::SCHEMA_ANALYSIS);
    assert_eq!(output.value["fixpoint_iteration_bound"], 40.0);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "states": 10, "transitions": 4}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
