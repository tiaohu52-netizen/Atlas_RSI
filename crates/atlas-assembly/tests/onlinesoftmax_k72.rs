//! K72 接入集成测试：`attention.online_softmax_error` 走 Catalog → adapter → atlas-online-softmax。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "attention.online_softmax_error",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_online_softmax::SCHEMA_ONLINESOFTMAX_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "updates": 8, "unit_roundoff": 1e-16}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_online_softmax::SCHEMA_ONLINESOFTMAX);
    assert_eq!(output.value["roundoff_growth"], 8e-16);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "updates": 8, "unit_roundoff": 1e-16}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
