//! K81 接入集成测试：`normdyn.activation_sparsity` 走 Catalog → adapter → atlas-actsparsity。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "normdyn.activation_sparsity",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_actsparsity::SCHEMA_ACTSPARSITY_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(
        json!({"n": 1, "activation_rate": 0.2, "neurons": 100}),
    );
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_actsparsity::SCHEMA_ACTSPARSITY);
    assert_eq!(output.value["sparsity"], 0.8);}

#[test]
fn honest_path_is_undetermined() {
    // `n = 0` 是规模缺失，validate 产出 Undetermined（不是补 0）。
    let result = invoke(
        json!({"n": 0, "activation_rate": 0.2, "neurons": 100}),
    );
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
