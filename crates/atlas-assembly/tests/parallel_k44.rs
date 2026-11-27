//! K44 接入集成测试：`cost.parallel_complexity` 走 Catalog → adapter → atlas-parallel。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "cost.parallel_complexity",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_parallel::SCHEMA_PARALLEL_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "work": 100.0, "span": 10.0, "p": 4}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_parallel::SCHEMA_PARALLEL);
    assert_eq!(output.value["work_span_time"], 35.0);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "work": 100.0, "span": 10.0, "p": 4}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
