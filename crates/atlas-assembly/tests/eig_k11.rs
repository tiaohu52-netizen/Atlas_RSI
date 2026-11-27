//! K11 接入集成测试：`spectral.eigen_condition` 走 Catalog → adapter → atlas-eig。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不构造真实特征系统。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "spectral.eigen_condition",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_eig::SCHEMA_EIGEN_CONDITION_REQUEST, value),
        )]),
    )
}

#[test]
fn normal_matrix_has_unit_condition_and_zero_departure() {
    let result = invoke(json!({
        "a": [[2.0, 0.0], [0.0, 3.0]],
        "right": [[1.0, 0.0], [0.0, 1.0]],
        "left": [[1.0, 0.0], [0.0, 1.0]],
        "eigenvalues": [[2.0, 0.0], [3.0, 0.0]],
        "e_norm": 0.01, "z": 0.0, "eps": 0.1, "spectral_norm": false, "n_max": 3
    }));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_eig::SCHEMA_EIGEN_CONDITION);
    assert_eq!(output.value["status"], "ready", "{output:#?}");
    assert_eq!(output.value["norm"], "F");
    let kappa = output.value["condition_numbers"].as_array().unwrap();
    assert!((kappa[0].as_f64().unwrap() - 1.0).abs() < 1e-15);
    assert!((kappa[1].as_f64().unwrap() - 1.0).abs() < 1e-15);
    assert!((output.value["bauers_fike_bound"].as_f64().unwrap() - 0.01).abs() < 1e-15);
    assert!(output.value["departure_from_normality"].as_f64().unwrap().abs() < 1e-15);
    assert_eq!(output.value["power_growth"].as_array().unwrap().len(), 4);
}

#[test]
fn pseudospectrum_membership_is_norm_explicit() {
    // A = 2I：z=0 的预解范数 = sqrt(2)/2 = 0.707 < 1/eps = 10 ⇒ 不在伪谱内。
    let result = invoke(json!({
        "a": [[2.0, 0.0], [0.0, 2.0]], "z": 0.0, "eps": 0.1, "spectral_norm": false
    }));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "missing", "缺特征向量 ⇒ 部分不可算：{output:#?}");
    assert_eq!(output.value["pseudospectrum_member"], false);
    assert_eq!(output.value["norm"], "F");

    // z = 2 是奇点 ⇒ undetermined。
    let result = invoke(json!({
        "a": [[2.0, 0.0], [0.0, 2.0]], "z": 2.0, "eps": 0.1
    }));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined", "{output:#?}");
    assert!(output.value["reason"].as_str().unwrap().contains("resolvent_singular"));
}

#[test]
fn spectral_norm_option_is_honest() {
    let result = invoke(json!({
        "a": [[3.0, 0.0], [0.0, 1.0]], "z": 0.0, "eps": 0.1, "spectral_norm": true
    }));
    let output = result.output.unwrap();
    assert_eq!(output.value["norm"], "2 (spectral)", "{output:#?}");
    // 谱范数下 ‖(2I)⁻¹‖₂ = 1/3；1/eps = 10 ⇒ 不在伪谱内。
    assert_eq!(output.value["pseudospectrum_member"], false);
}
