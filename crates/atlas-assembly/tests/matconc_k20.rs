//! K20 接入集成测试：`uncertainty.matrix_concentration` 走 Catalog → adapter → atlas-matconc。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不构造随机矩阵。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "uncertainty.matrix_concentration",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_matconc::SCHEMA_MATCONC_REQUEST, value),
        )]),
    )
}

#[test]
fn bernstein_tail_is_reported_with_dimension_factor() {
    let result = invoke(json!({
        "kind": "bernstein", "d": 10, "t": 6.0, "sigma_sq": 4.0, "r": 1.0
    }));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_matconc::SCHEMA_MATCONC);
    assert_eq!(output.value["status"], "ready");
    assert_eq!(output.value["d"], 10);
    assert!((output.value["failure_probability"].as_f64().unwrap() - 10.0 * (-3.0f64).exp()).abs() < 1e-15);
    assert_eq!(output.value["vacuous"], false);
}

#[test]
fn vacuous_bound_is_flagged() {
    let result = invoke(json!({
        "kind": "bernstein", "d": 100, "t": 0.01, "sigma_sq": 4.0, "r": 1.0
    }));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["vacuous"], true, "{output:#?}");
}

#[test]
fn hoeffding_tail_and_honest_paths() {
    let result = invoke(json!({
        "kind": "hoeffding", "d": 5, "t": 3.0, "sum_range_sq": 9.0
    }));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert!((output.value["failure_probability"].as_f64().unwrap() - 5.0 * (-2.0f64).exp()).abs() < 1e-15);

    let result = invoke(json!({"kind": "chernoff", "d": 5, "t": 3.0}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("unknown_kind")));

    let result = invoke(json!({"kind": "bernstein", "d": 5, "t": 2.0}));
    assert_eq!(result.status, ResultStatus::NeedsInput, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("sigma_sq")));
}
