//! K60 接入集成测试：`structure.ssa_form` 走 Catalog → adapter → atlas-ssa。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "structure.ssa_form",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_ssa::SCHEMA_SSA_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "edges": 6, "blocks": 4}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_ssa::SCHEMA_SSA);
    assert_eq!(output.value["phi_bound"], 6.0);}

#[test]
fn honest_path_is_undetermined() {
    // `n = 0` 是规模缺失，validate 产出 Undetermined（不是补 0）。
    let result = invoke(json!({"n": 0, "edges": 6, "blocks": 4}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
