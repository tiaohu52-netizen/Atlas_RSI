//! K62 接入集成测试：`structure.format_semantics` 走 Catalog → adapter → atlas-format。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "structure.format_semantics",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_format::SCHEMA_FORMAT_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "productions": 12, "unambiguous": true}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_format::SCHEMA_FORMAT);
    assert_eq!(output.value["parseable_uniquely"], json!(true));}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "productions": 12, "unambiguous": true}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
