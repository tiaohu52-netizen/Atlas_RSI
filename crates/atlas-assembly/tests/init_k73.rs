//! K73 接入集成测试：`normdyn.initialization_spectrum` 走 Catalog → adapter → atlas-init。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "normdyn.initialization_spectrum",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_init::SCHEMA_INIT_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "fan_in": 4, "fan_out": 8}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_init::SCHEMA_INIT);
    assert_eq!(output.value["xavier_variance"], 2.0/12.0);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "fan_in": 4, "fan_out": 8}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
