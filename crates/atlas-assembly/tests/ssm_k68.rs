//! K68 接入集成测试：`attention.state_space_model` 走 Catalog → adapter → atlas-ssm。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "attention.state_space_model",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_ssm::SCHEMA_SSM_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "d": 4, "k": 8, "dt": 0.01}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_ssm::SCHEMA_SSM);
    assert_eq!(output.value["state_dim"], 32.0);}

#[test]
fn honest_path_is_undetermined() {
    // `n = 0` 是规模缺失，validate 产出 Undetermined（不是补 0）。
    let result = invoke(json!({"n": 0, "d": 4, "k": 8, "dt": 0.01}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
