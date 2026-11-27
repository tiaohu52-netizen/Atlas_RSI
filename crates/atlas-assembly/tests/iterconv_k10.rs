//! K10 接入集成测试：`compute.iterative_convergence` 走 Catalog → adapter → atlas-iterconv。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不执行迭代。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "compute.iterative_convergence",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_iterconv::SCHEMA_ITERCONV_REQUEST, value),
        )]),
    )
}

#[test]
fn stationary_and_sor_paths() {
    let result = invoke(json!({"method": "jacobi", "spectral_radius": 0.5}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_iterconv::SCHEMA_ITERCONV);
    assert_eq!(output.value["status"], "ready");
    assert_eq!(output.value["rate"], 0.5);
    assert_eq!(output.value["converges"], true);

    let result = invoke(json!({
        "method": "sor", "rho_jacobi": 0.5, "spectral_radius": 0.4
    }));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert!((output.value["sor_optimal_omega"].as_f64().unwrap() - 1.0717967697244908).abs() < 1e-15);
    assert_eq!(output.value["rate"], 0.4);
}

#[test]
fn cg_rate_and_error_bound() {
    let result = invoke(json!({
        "method": "cg", "kappa": 100.0, "iterations": 10, "e0": 1.0
    }));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert!((output.value["rate"].as_f64().unwrap() - 9.0 / 11.0).abs() < 1e-15);
    assert!((output.value["error_bound"].as_f64().unwrap() - 0.26886126549862405).abs() < 1e-15);
}

#[test]
fn gmres_is_honestly_undetermined() {
    let result = invoke(json!({"method": "gmres", "kappa": 100.0}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined", "{output:#?}");
    assert!(output.value["reason"].as_str().unwrap().contains("gmres_needs_spectrum"));
}

#[test]
fn missing_and_unknown_paths() {
    let result = invoke(json!({"method": "jacobi"}));
    assert_eq!(result.status, ResultStatus::NeedsInput, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("spectral_radius")));

    let result = invoke(json!({"method": "multigrid"}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("unknown_method")));
}
