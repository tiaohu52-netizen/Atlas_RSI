//! K55 接入集成测试：`structure.model_checking` 走 Catalog → adapter → atlas-modelcheck。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "structure.model_checking",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_modelcheck::SCHEMA_MODELCHECK_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "states": 10, "formula_len": 3}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_modelcheck::SCHEMA_MODELCHECK);
    assert_eq!(output.value["ctl_complexity"], 30.0);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "states": 10, "formula_len": 3}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
