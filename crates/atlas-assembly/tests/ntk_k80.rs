//! K80 接入集成测试：`learning.ntk_gradient_flow` 走 Catalog → adapter → atlas-ntk。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "learning.ntk_gradient_flow",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_ntk::SCHEMA_NTK_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "lambda_min": 0.5, "t": 2.0}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_ntk::SCHEMA_NTK);
    assert_eq!(output.value["convergence_factor"], (-1.0f64).exp());}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "lambda_min": 0.5, "t": 2.0}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
