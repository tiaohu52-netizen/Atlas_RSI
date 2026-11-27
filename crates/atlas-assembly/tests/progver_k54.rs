//! K54 接入集成测试：`structure.program_verification` 走 Catalog → adapter → atlas-progver。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "structure.program_verification",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_progver::SCHEMA_PROGVER_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "statements": 5}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_progver::SCHEMA_PROGVER);
    assert_eq!(output.value["wp_depth"], 5.0);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "statements": 5}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
