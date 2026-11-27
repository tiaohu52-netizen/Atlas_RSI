//! K84 接入集成测试：`learning.regret_bound` 走 Catalog → adapter → atlas-regret。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "learning.regret_bound",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_regret::SCHEMA_REGRET_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "t": 16, "n_experts": 4}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_regret::SCHEMA_REGRET);
    assert_eq!(output.value["regret_bound"], 4.0 * (4.0f64).ln().sqrt());}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "t": 16, "n_experts": 4}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
