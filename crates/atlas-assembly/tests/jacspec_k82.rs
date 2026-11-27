//! K82 接入集成测试：`normdyn.dynamic_isometry` 走 Catalog → adapter → atlas-jacspec。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "normdyn.dynamic_isometry",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_jacspec::SCHEMA_JACSPEC_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "sigma_max": 1.2}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_jacspec::SCHEMA_JACSPEC);
    assert!((output.value["deviation"].as_f64().unwrap() - 0.2).abs() < 1e-15);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "sigma_max": 1.2}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
