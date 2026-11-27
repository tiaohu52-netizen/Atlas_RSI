//! K92 接入集成测试：`lowrank.compressed_sensing_bound` 走 Catalog → adapter → atlas-csbound。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "lowrank.compressed_sensing_bound",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_csbound::SCHEMA_CSBOUND_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "k": 1, "mu": 0.5}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_csbound::SCHEMA_CSBOUND);
    assert_eq!(output.value["coherence_bound"], 1.5);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "k": 1, "mu": 0.5}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
