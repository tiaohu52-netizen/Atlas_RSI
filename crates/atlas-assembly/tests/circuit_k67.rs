//! K67 接入集成测试：`attention.circuit_complexity` 走 Catalog → adapter → atlas-circuit。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "attention.circuit_complexity",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_circuit::SCHEMA_CIRCUIT_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "depth": 2, "width": 4, "heads": 8}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_circuit::SCHEMA_CIRCUIT);
    assert_eq!(output.value["circuit_size_bound"], 256.0);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "depth": 2, "width": 4, "heads": 8}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
