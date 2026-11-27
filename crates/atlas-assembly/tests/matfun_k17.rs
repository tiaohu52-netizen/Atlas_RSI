//! K17 接入集成测试：`spectral.matrix_function` 走 Catalog → adapter → atlas-matfun。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不计算矩阵函数。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "spectral.matrix_function",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_matfun::SCHEMA_MATFUN_REQUEST, value),
        )]),
    )
}

#[test]
fn exp_bound_and_condition_are_reported() {
    let result = invoke(json!({"a_norm": 2.0, "l_norm": 3.0, "f_norm": 6.0}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_matfun::SCHEMA_MATFUN);
    assert_eq!(output.value["status"], "ready");
    assert!((output.value["exp_norm_bound"].as_f64().unwrap() - 7.38905609893065).abs() < 1e-12);
    assert_eq!(output.value["condition_number"], 1.0);
}

#[test]
fn sign_newton_domain_is_honest() {
    let result = invoke(json!({"a_norm": 2.0, "eigenvalue_real_parts": [0.0, 1.0]}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined", "{output:#?}");
    assert_eq!(output.value["sign_newton_converges"], false);

    let result = invoke(json!({"a_norm": -1.0}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("a_norm_invalid")));
}
