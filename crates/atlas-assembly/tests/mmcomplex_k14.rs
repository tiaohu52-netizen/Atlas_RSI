//! K14 接入集成测试：`cost.mm_complexity` 走 Catalog → adapter → atlas-mmcomplex。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不执行矩阵乘法。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "cost.mm_complexity",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_mmcomplex::SCHEMA_MMCOMPLEX_REQUEST, value),
        )]),
    )
}

#[test]
fn complexity_data_is_reported() {
    let result = invoke(json!({"n": 8}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_mmcomplex::SCHEMA_MMCOMPLEX);
    assert_eq!(output.value["status"], "ready");
    assert_eq!(output.value["classical_flops"], 1024.0);
    assert_eq!(output.value["strassen_exponent"], 2.807354922057604);
    assert_eq!(output.value["omega_best_known"], 2.3728596);
    assert_eq!(output.value["strassen_error_factor"], 8.0);
    let ratio = output.value["speedup_ratio"].as_f64().unwrap();
    assert!(ratio > 0.0 && ratio < 1.0, "{ratio}");
}

#[test]
fn invalid_n_is_undetermined() {
    let result = invoke(json!({"n": 0}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("n_invalid")));
}
