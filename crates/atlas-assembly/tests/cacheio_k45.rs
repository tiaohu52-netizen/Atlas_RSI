//! K45 接入集成测试：`cost.cache_io` 走 Catalog → adapter → atlas-cacheio。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "cost.cache_io",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_cacheio::SCHEMA_CACHEIO_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 8, "m": 16.0, "b": 2.0}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_cacheio::SCHEMA_CACHEIO);
    assert_eq!(output.value["matmul_io"], 64.0);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "m": 16.0, "b": 2.0}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
