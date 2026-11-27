//! K93 接入集成测试：`lowrank.tensor_identifiability` 走 Catalog → adapter → atlas-tensorid。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "lowrank.tensor_identifiability",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_tensorid::SCHEMA_TENSORID_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "dims": [2,3,4]}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_tensorid::SCHEMA_TENSORID);
    assert_eq!(output.value["cp_rank_upper_bound"], 6);}

#[test]
fn honest_path_is_undetermined() {
    // `n = 0` 是规模缺失，validate 产出 Undetermined（不是补 0）。
    let result = invoke(json!({"n": 0, "dims": [2, 3, 4]}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
