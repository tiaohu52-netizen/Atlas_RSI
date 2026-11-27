//! K16 接入集成测试：`compute.lp_complexity` 走 Catalog → adapter → atlas-lpcomplex。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不求解 LP。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "compute.lp_complexity",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_lpcomplex::SCHEMA_LPCOMPLEX_REQUEST, value),
        )]),
    )
}

#[test]
fn complexity_and_gap_are_reported() {
    let result = invoke(json!({"n": 16, "l_bits": 2.0}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_lpcomplex::SCHEMA_LPCOMPLEX);
    assert_eq!(output.value["status"], "ready");
    // 2^n 经 exp(n·log2) 计算对 n=16 得 65535.99999999998；与公式库同口径，按误差判定。
    assert!((output.value["klee_minty_worst_case"].as_f64().unwrap() - 65536.0).abs() < 1e-9);
    assert_eq!(output.value["interior_point_complexity"], 8.0);
}

#[test]
fn ill_conditioned_is_undetermined() {
    let result = invoke(json!({"n": 16, "renegar_condition": 1e20, "unit_roundoff": 1e-16}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined", "{output:#?}");
    assert_eq!(output.value["ill_conditioned"], true);

    let result = invoke(json!({"n": 0}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("n_zero")));
}
