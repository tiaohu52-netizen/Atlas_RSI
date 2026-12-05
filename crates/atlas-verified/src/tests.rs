//! K23 接入测试：闭式参照全部手算（Rump 后向误差），独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::verified::*;

#[test]
fn backward_error_matches_hand_value() {
    // 0.5/(2·3+4) = 0.05。
    assert!((backward_error(0.5, 2.0, 3.0, 4.0).unwrap() - 0.05).abs() < 1e-15);
    match backward_error(0.5, 0.0, 0.0, 0.0) {
        Err(VerifiedError::Undetermined(reason)) => {
            assert!(reason.contains("degenerate_system"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn evaluate_paths_are_honest() {
    let reading = evaluate_verified(
        &serde_json::from_value(
            json!({"residual_norm": 0.5, "a_norm": 2.0, "x_norm": 3.0, "b_norm": 4.0}),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert!(reading.verified);
    assert_eq!(reading.existence_uniqueness, "needs_interval_kernel");

    // η ≥ 1 ⇒ undetermined。
    let reading = evaluate_verified(
        &serde_json::from_value(
            json!({"residual_norm": 20.0, "a_norm": 2.0, "x_norm": 3.0, "b_norm": 4.0}),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "undetermined", "{reading:#?}");
    assert!(!reading.verified);
}

fn request(residual_norm: f64, a_norm: f64, x_norm: f64, b_norm: f64) -> VerifiedRequest {
    serde_json::from_value(json!({
        "residual_norm": residual_norm, "a_norm": a_norm, "x_norm": x_norm, "b_norm": b_norm
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_verified(&request(0.5, 2.0, 3.0, 4.0)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["backward_error"].as_str(), Some("verified_backward_error"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("verified_backward_error").is_some(), "绑定的公式必须可解析");
    let formula = match lib
        .eval(
            "verified_backward_error",
            &[Value::Scalar(0.5), Value::Scalar(2.0), Value::Scalar(3.0), Value::Scalar(4.0)],
        )
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("verified_backward_error 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.backward_error, formula, "生产值必须来自公式求值器");
}

#[test]
fn backward_error_matches_independent_oracle() {
    // 独立手算闭式真值 η = ‖r‖/(‖A‖‖x‖+‖b‖)，不取自被测实现。
    for (r, a, x, b) in [
        (0.5, 2.0, 3.0, 4.0),
        (1.0, 1.0, 1.0, 1.0),
        (2.0, 3.0, 0.0, 1.0),
        (0.0, 5.0, 5.0, 5.0),
    ] {
        let oracle = r / (a * x + b);
        let got = backward_error(r, a, x, b).unwrap();
        assert!((got - oracle).abs() < 1e-12, "r={r},A={a},x={x},b={b}: {got} vs {oracle}");
        let reading = evaluate_verified(&request(r, a, x, b)).unwrap();
        assert_eq!(reading.backward_error, got);
        assert_eq!(reading.verified, oracle < 1.0);
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    // 退化系统（分母 0）。
    let err = backward_error(0.5, 0.0, 0.0, 0.0).unwrap_err();
    assert!(matches!(err, VerifiedError::Undetermined(_)), "{err:?}");
    assert!(err.reason().contains("degenerate_system"));
    // 负残差 / 负范数 / 非有限残差。
    assert!(matches!(backward_error(-1.0, 2.0, 3.0, 4.0), Err(VerifiedError::Undetermined(_))));
    assert!(matches!(backward_error(0.5, -1.0, 3.0, 4.0), Err(VerifiedError::Undetermined(_))));
    assert!(matches!(backward_error(f64::NAN, 2.0, 3.0, 4.0), Err(VerifiedError::Undetermined(_))));
    // η ≥ 1 ⇒ 验证不通过，status undetermined（保留读数，不冒充已验证）。
    let reading = evaluate_verified(&request(20.0, 2.0, 3.0, 4.0)).unwrap();
    assert_eq!(reading.status, "undetermined");
    assert!(!reading.verified);
}
