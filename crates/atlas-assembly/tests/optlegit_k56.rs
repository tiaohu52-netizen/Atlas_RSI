//! K56 接入集成测试：`structure.optimization_legality` 走 Catalog → adapter → atlas-optlegit。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "structure.optimization_legality",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_optlegit::SCHEMA_OPTLEGIT_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "edges": 3, "alias_free": true}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_optlegit::SCHEMA_OPTLEGIT);
    assert_eq!(output.value["reorder_legal"], json!(true));}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "edges": 3, "alias_free": true}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
