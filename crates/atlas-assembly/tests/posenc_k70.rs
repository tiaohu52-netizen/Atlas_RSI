//! K70 接入集成测试：`attention.positional_algebra` 走 Catalog → adapter → atlas-posenc。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "attention.positional_algebra",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_posenc::SCHEMA_POSENC_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "dimensions": 8, "frequencies": 8}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_posenc::SCHEMA_POSENC);
    assert_eq!(output.value["aliasing_free"], json!(true));}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "dimensions": 8, "frequencies": 8}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
