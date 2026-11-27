//! K86 接入集成测试：`learning.posterior_contraction` 走 Catalog → adapter → atlas-bayes。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "learning.posterior_contraction",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_bayes::SCHEMA_BAYES_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "samples": 100, "alpha": 1.0}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_bayes::SCHEMA_BAYES);
    assert!((output.value["contraction_rate"].as_f64().unwrap() - 100.0f64.powf(-1.0/3.0)).abs() < 1e-12);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "samples": 100, "alpha": 1.0}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
