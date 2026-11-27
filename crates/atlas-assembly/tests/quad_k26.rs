//! K26 接入集成测试：`uncertainty.quadrature_error` 走 Catalog → adapter → atlas-quad。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不执行求积。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "uncertainty.quadrature_error",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_quad::SCHEMA_QUAD_REQUEST, value),
        )]),
    )
}

#[test]
fn quadrature_laws_are_reported() {
    let result = invoke(json!({"n": 3, "rho": 2.0}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_quad::SCHEMA_QUAD);
    assert_eq!(output.value["status"], "ready");
    assert_eq!(output.value["exactness_degree"], 5);
    assert!((output.value["spectral_error_bound"].as_f64().unwrap() - 1.0 / 64.0).abs() < 1e-15);
}

#[test]
fn non_analytic_rho_is_undetermined() {
    let result = invoke(json!({"n": 3, "rho": 1.0}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined", "{output:#?}");
}
