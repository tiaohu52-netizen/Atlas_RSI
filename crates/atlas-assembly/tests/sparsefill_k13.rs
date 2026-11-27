//! K13 接入集成测试：`cost.fill` 走 Catalog → adapter → atlas-sparsefill。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不构造稀疏矩阵。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "cost.fill",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_sparsefill::SCHEMA_SPARSEFILL_BOUND_REQUEST, value),
        )]),
    )
}

#[test]
fn grid_laws_are_reported() {
    let result = invoke(json!({"n": 16, "grid_dim": 2}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_sparsefill::SCHEMA_SPARSEFILL_BOUND);
    assert_eq!(output.value["status"], "ready");
    assert_eq!(output.value["treewidth"], 16);
    assert_eq!(output.value["max_fill_degree_lower_bound"], 16);
    assert!((output.value["elimination_height"].as_f64().unwrap() - 4.0).abs() < 1e-15);
    assert!((output.value["fill_order"].as_f64().unwrap() - 1024.0).abs() < 1e-15);
    assert!((output.value["flops_order"].as_f64().unwrap() - 4096.0).abs() < 1e-15);
    assert_eq!(output.value["ordering"], "nested_dissection");
}

#[test]
fn unsupported_dimension_is_undetermined() {
    let result = invoke(json!({"n": 8, "grid_dim": 3}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("dim_not_supported")));

    let result = invoke(json!({"n": 1, "grid_dim": 2}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("n_too_small")));
}
