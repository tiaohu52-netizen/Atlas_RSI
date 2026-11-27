//! K96 接入集成测试：`learning.label_noise` 走 Catalog → adapter → atlas-labelnoise。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "learning.label_noise",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_labelnoise::SCHEMA_LABELNOISE_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "eta": 0.1, "risk": 0.2}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_labelnoise::SCHEMA_LABELNOISE);
    assert_eq!(output.value["noisy_risk"], 0.9*0.2 + 0.1*0.8);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "eta": 0.1, "risk": 0.2}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
