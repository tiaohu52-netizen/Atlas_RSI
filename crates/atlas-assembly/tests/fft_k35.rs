//! K35 接入集成测试：`cost.fft` 走 Catalog → adapter → atlas-fft。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不执行 FFT。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "cost.fft",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_fft::SCHEMA_FFT_REQUEST, value),
        )]),
    )
}

#[test]
fn fft_laws_are_reported() {
    let result = invoke(json!({"n": 8, "rate_constant": 0.125}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_fft::SCHEMA_FFT);
    assert_eq!(output.value["status"], "ready");
    assert_eq!(output.value["fft_flops"], 12.0);
    assert!((output.value["spectral_error_bound"].as_f64().unwrap() - (-1.0f64).exp()).abs() < 1e-15);
}

#[test]
fn invalid_n_is_undetermined() {
    let result = invoke(json!({"n": 0}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("n_invalid")));
}
