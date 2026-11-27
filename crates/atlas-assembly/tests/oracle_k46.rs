//! K46 接入集成测试：`compute.oracle_complexity` 走 Catalog → adapter → atlas-oracle。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "compute.oracle_complexity",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_oracle::SCHEMA_ORACLE_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "epsilon": 0.1}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_oracle::SCHEMA_ORACLE);
    // 1/ε² 的浮点计算对 ε=0.1 得 99.99999999999999；按绝对误差判定，不要求逐位相等。
    assert!((output.value["nonsmooth_lower_bound"].as_f64().unwrap() - 100.0).abs() < 1e-9);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "epsilon": 0.1}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
