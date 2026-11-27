//! K53 接入集成测试：`structure.type_system` 走 Catalog → adapter → atlas-typesys。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "structure.type_system",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_typesys::SCHEMA_TYPESYS_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "rules": 8}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_typesys::SCHEMA_TYPESYS);
    assert_eq!(output.value["derivation_complexity"], 8.0);}

#[test]
fn honest_path_is_undetermined() {
    // `n = 0` 是规模缺失，validate 产出 Undetermined（不是补 0）。
    let result = invoke(json!({"n": 0, "rules": 8}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
