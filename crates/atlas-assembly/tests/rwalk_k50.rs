//! K50 接入集成测试：`uncertainty.random_walk_mixing` 走 Catalog → adapter → atlas-rwalk。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "uncertainty.random_walk_mixing",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_rwalk::SCHEMA_RWALK_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "lambda2": 0.5}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_rwalk::SCHEMA_RWALK);
    assert_eq!(output.value["spectral_gap"], 0.5);}

#[test]
fn honest_path_is_undetermined() {
    // `n = 0` 是规模缺失，validate 产出 Undetermined（不是补 0）。
    let result = invoke(json!({"n": 0, "lambda2": 0.5}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
