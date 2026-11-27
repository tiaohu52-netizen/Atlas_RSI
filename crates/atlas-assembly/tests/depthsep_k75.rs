//! K75 接入集成测试：`normdyn.depth_separation` 走 Catalog → adapter → atlas-depthsep。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "normdyn.depth_separation",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_depthsep::SCHEMA_DEPTHSEP_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "depth": 2, "width": 16}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_depthsep::SCHEMA_DEPTHSEP);
    assert_eq!(output.value["advantage"], (2.0f64).exp());}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "depth": 2, "width": 16}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
