//! K85 接入集成测试：`learning.rl_sample_complexity` 走 Catalog → adapter → atlas-rlsample。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "learning.rl_sample_complexity",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_rlsample::SCHEMA_RLSAMPLE_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "states": 5, "actions": 5, "horizon": 20, "epsilon": 0.25}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_rlsample::SCHEMA_RLSAMPLE);
    assert_eq!(output.value["sample_complexity"], 8000.0);}

#[test]
fn honest_path_is_undetermined() {
    // `n = 0` 是规模缺失，validate 产出 Undetermined（不是补 0）。
    let result = invoke(json!({"n": 0, "states": 5, "actions": 5, "horizon": 20, "epsilon": 0.25}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
