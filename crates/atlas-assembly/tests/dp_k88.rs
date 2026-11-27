//! K88 接入集成测试：`learning.dp_composition` 走 Catalog → adapter → atlas-dp。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "learning.dp_composition",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_dp::SCHEMA_DP_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "steps": 10, "epsilon": 0.1, "delta": 0.05}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_dp::SCHEMA_DP);
    assert_eq!(output.value["basic_composition"], 1.0);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "steps": 10, "epsilon": 0.1, "delta": 0.05}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
