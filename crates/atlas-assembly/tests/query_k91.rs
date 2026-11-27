//! K91 接入集成测试：`learning.communication_query_lower_bounds` 走 Catalog → adapter → atlas-query。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "learning.communication_query_lower_bounds",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_query::SCHEMA_QUERY_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 8}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_query::SCHEMA_QUERY_COMPLEXITY);
    assert_eq!(output.value["binary_search_queries"], 3.0);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
