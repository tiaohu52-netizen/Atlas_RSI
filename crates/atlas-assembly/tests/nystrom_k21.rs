//! K21 接入集成测试：`uncertainty.kernel_approximation` 走 Catalog → adapter → atlas-nystrom。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不计算核矩阵伪逆。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "uncertainty.kernel_approximation",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_nystrom::SCHEMA_NYSTROM_REQUEST, value),
        )]),
    )
}

#[test]
fn nystrom_bounds_are_reported() {
    let result = invoke(json!({"n": 100, "k": 10, "tail_sq": 5.0, "leverage_sq_sum": 2.0}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_nystrom::SCHEMA_NYSTROM);
    assert_eq!(output.value["status"], "ready");
    assert_eq!(output.value["baseline_sq_bound"], 55.0);
    assert_eq!(output.value["error_sq_bound"], 75.0);
    assert_eq!(output.value["leverage_term"], 20.0);
}

#[test]
fn k_exceeding_n_is_undetermined() {
    let result = invoke(json!({"n": 10, "k": 20, "tail_sq": 5.0}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("k_exceeds_n")));
}
