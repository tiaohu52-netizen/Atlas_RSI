//! K27 接入集成测试：`uncertainty.qmc_discrepancy` 走 Catalog → adapter → atlas-qmc。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不生成点集。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "uncertainty.qmc_discrepancy",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_qmc::SCHEMA_QMC_REQUEST, value),
        )]),
    )
}

#[test]
fn discrepancy_laws_are_reported() {
    let result = invoke(json!({"n": 100, "d": 2, "variation": 2.0}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_qmc::SCHEMA_QMC);
    assert_eq!(output.value["status"], "ready");
    assert!((output.value["koksma_hlawka_bound"].as_f64().unwrap() - 0.4240).abs() < 1e-3);
    assert_eq!(output.value["mc_rate"], 0.1);
}

#[test]
fn invalid_n_is_undetermined() {
    let result = invoke(json!({"n": 1, "d": 2}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("n_invalid")));
}
