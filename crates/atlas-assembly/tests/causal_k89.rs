//! K89 接入集成测试：`learning.causal_identifiability` 走 Catalog → adapter → atlas-causal。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "learning.causal_identifiability",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_causal::SCHEMA_CAUSAL_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "parents": 3, "identifiable": true}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_causal::SCHEMA_CAUSAL);
    assert_eq!(output.value["identifiable_verdict"], json!(true));}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "parents": 3, "identifiable": true}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
