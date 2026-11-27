//! K64 接入集成测试：`structure.data_race` 走 Catalog → adapter → atlas-race。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "structure.data_race",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_race::SCHEMA_RACE_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "events": 10, "locks": 3}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_race::SCHEMA_RACE);
    assert_eq!(output.value["detection_complexity"], 30.0);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "events": 10, "locks": 3}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
