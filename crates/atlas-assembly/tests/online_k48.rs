//! K48 接入集成测试：`learning.online_regret` 走 Catalog → adapter → atlas-online。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "learning.online_regret",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_online::SCHEMA_ONLINE_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "t": 16, "n_experts": 4}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_online::SCHEMA_ONLINE);
    assert_eq!(output.value["ftrl_bound"], 4.0);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "t": 16, "n_experts": 4}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
