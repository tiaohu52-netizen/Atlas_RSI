//! K31 接入集成测试：`uncertainty.fem_error` 走 Catalog → adapter → atlas-fem。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不组装刚度矩阵。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "uncertainty.fem_error",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_fem::SCHEMA_FEM_REQUEST, value),
        )]),
    )
}

#[test]
fn fem_laws_are_reported() {
    let result = invoke(json!({"h": 0.1, "k": 1, "cea_constant": 2.0, "best_approximation": 0.01}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_fem::SCHEMA_FEM);
    assert_eq!(output.value["status"], "ready");
    assert!((output.value["interpolation_order"].as_f64().unwrap() - 0.01).abs() < 1e-15);
    assert_eq!(output.value["cea_bound"], 0.02);
}

#[test]
fn invalid_h_is_undetermined() {
    let result = invoke(json!({"h": 0.0, "k": 1}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("h_invalid")));
}
