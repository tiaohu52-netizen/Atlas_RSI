//! K74 接入集成测试：`attention.lipschitz_constant` 走 Catalog → adapter → atlas-lipschitz。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "attention.lipschitz_constant",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_lipschitz::SCHEMA_LIPSCHITZ_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "layer_norms": 2.5}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_lipschitz::SCHEMA_LIPSCHITZ);
    assert_eq!(output.value["lipschitz_bound"], 2.5);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "layer_norms": 2.5}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
