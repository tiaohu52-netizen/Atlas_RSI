//! K61 接入集成测试：`cost.allocator_fragmentation` 走 Catalog → adapter → atlas-allocator。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "cost.allocator_fragmentation",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_allocator::SCHEMA_ALLOCATOR_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "max_block": 8.0, "min_block": 2.0, "heap": 100.0}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_allocator::SCHEMA_ALLOCATOR);
    assert_eq!(output.value["fragmentation_bound"], 300.0);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "max_block": 8.0, "min_block": 2.0, "heap": 100.0}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
