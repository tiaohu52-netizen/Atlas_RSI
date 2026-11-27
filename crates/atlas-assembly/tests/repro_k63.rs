//! K63 接入集成测试：`numeric.reproducibility` 走 Catalog → adapter → atlas-repro。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "numeric.reproducibility",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_repro::SCHEMA_REPRO_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "steps": 7, "deterministic": true}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_repro::SCHEMA_REPRO);
    assert_eq!(output.value["reproducible"], json!(true));}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "steps": 7, "deterministic": true}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
