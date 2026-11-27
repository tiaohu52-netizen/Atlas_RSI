//! K94 接入集成测试：`learning.gnn_expressivity` 走 Catalog → adapter → atlas-gnn。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "learning.gnn_expressivity",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_gnn::SCHEMA_GNN_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "nodes": 5, "layers": 3}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_gnn::SCHEMA_GNN);
    assert_eq!(output.value["wl_rounds_bound"], 4.0);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "nodes": 5, "layers": 3}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
