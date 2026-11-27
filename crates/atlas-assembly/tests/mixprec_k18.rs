//! K18 接入集成测试：`compute.iterative_refinement` 走 Catalog → adapter → atlas-mixprec。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不执行 LU 或迭代。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "compute.iterative_refinement",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_mixprec::SCHEMA_MIXPREC_BOUND_REQUEST, value),
        )]),
    )
}

#[test]
fn single_precision_lu_double_residual_converges() {
    let u_lu = 2.0f64.powi(-24);
    let u_r = 2.0f64.powi(-53);
    let result = invoke(json!({
        "kappa": 1e4, "u_lu": u_lu, "u_r": u_r, "e0": 1.0, "tolerance": 1e-9
    }));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_mixprec::SCHEMA_MIXPREC_BOUND);
    assert_eq!(output.value["status"], "ready", "{output:#?}");
    assert_eq!(output.value["converges"], true);
    assert!((output.value["convergence_factor"].as_f64().unwrap() - 5.9604644775390625e-4).abs() < 1e-18);
    assert!((output.value["fixed_point"].as_f64().unwrap() - 1.1108851637808908e-12).abs() < 1e-25);
    assert!((output.value["iterations_to_tolerance"].as_f64().unwrap() - 2.791089772111073).abs() < 1e-12);
}

#[test]
fn coarsest_acceptable_precision_is_selected() {
    let u_lu = 2.0f64.powi(-24);
    let u_r = 2.0f64.powi(-53);
    let result = invoke(json!({
        "kappa": 1e4, "u_lu": u_lu, "u_r": u_r,
        "available_precisions": [2.0f64.powi(-8), 2.0f64.powi(-11), 2.0f64.powi(-24), 2.0f64.powi(-53)],
        "target_rho": 0.5, "tolerance": 1e-9
    }));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "ready", "{output:#?}");
    // 最粗可接受者是 2⁻²⁴（不是更精的 2⁻⁵³）。
    assert!((output.value["selected_precision"].as_f64().unwrap() - u_lu).abs() < 1e-20);
}

#[test]
fn undetermined_and_missing_paths_are_honest() {
    // κ·u_lu = 1 ⇒ 不收敛。
    let result = invoke(json!({"kappa": 1e4, "u_lu": 1e-4, "u_r": 1e-8}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("no_convergence")));

    // tol ≤ e* ⇒ 迭代次数不可定义。
    let result = invoke(json!({
        "kappa": 1e3, "u_lu": 1e-4, "u_r": 1e-8, "e0": 1.0, "tolerance": 1e-9
    }));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("iteration_count_undefined")));

    // 缺 tolerance 却要求选精度 ⇒ missing。
    let result = invoke(json!({
        "kappa": 1e4, "u_lu": 2.0f64.powi(-24), "u_r": 2.0f64.powi(-53),
        "available_precisions": [2.0f64.powi(-24)]
    }));
    assert_eq!(result.status, ResultStatus::NeedsInput, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("tolerance")));
}

#[test]
fn estimator_is_not_mixed_with_k0_or_k1() {
    // 建边四条件之 4：本读数产迭代精化的收敛因子/极限误差，
    // 与 K0 的单次归约算术误差、K1 的后向误差证书不是同一 estimator。
    let result = invoke(json!({"kappa": 1e3, "u_lu": 1e-4, "u_r": 1e-8}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["provenance"]["estimator"], "iterative_refinement_convergence");
    assert_eq!(output.value["convergence_factor"].as_f64().unwrap(), 0.1);
}
