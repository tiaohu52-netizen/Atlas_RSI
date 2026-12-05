//! K37 接入测试：闭式参照全部手算（Tikhonov 偏差—方差分解），独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::invreg::*;

#[test]
fn regularization_laws_match_hand_values() {
    // λ=0.01, α=1 ⇒ 0.01；总误差 = 0.0001 + 0.001 = 0.0011。
    assert!((bias(0.01, 1.0).unwrap() - 0.01).abs() < 1e-15);
    assert!((total_error(0.0001, 0.001).unwrap() - 0.0011).abs() < 1e-15);
    match bias(0.0, 1.0) {
        Err(InvRegError::Undetermined(reason)) => {
            assert!(reason.contains("lambda_invalid"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn optimal_parameter_is_honestly_undetermined() {
    let reading = evaluate_invreg(
        &serde_json::from_value(
            json!({"lambda": 0.01, "source_exponent": 1.0, "noise_variance": 0.001}),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert!((reading.bias.unwrap() - 0.01).abs() < 1e-15);
    assert!((reading.total_error.unwrap() - 0.0011).abs() < 1e-15);

    let reading = evaluate_invreg(
        &serde_json::from_value(json!({"request_optimal_parameter": true})).unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "undetermined", "{reading:#?}");
    assert!(reading
        .reason
        .unwrap()
        .contains("optimal_parameter_not_registered"));
}

fn request(lambda: f64, alpha: f64, variance: f64) -> InvRegRequest {
    serde_json::from_value(json!({
        "lambda": lambda, "source_exponent": alpha, "noise_variance": variance
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_invreg(&request(0.01, 1.0, 0.001)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["bias"].as_str(), Some("inv_tikhonov_bias"));
    assert_eq!(bindings["bias_sq"].as_str(), Some("inv_tikhonov_bias_sq"));
    assert_eq!(bindings["total_error"].as_str(), Some("inv_tikhonov_error"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    for name in ["inv_tikhonov_bias", "inv_tikhonov_bias_sq", "inv_tikhonov_error"] {
        assert!(lib.get(name).is_some(), "绑定的公式必须可解析: {name}");
    }
    let scalar = |name: &str, args: &[Value]| -> f64 {
        match lib.eval(name, args).unwrap().unwrap() {
            Value::Scalar(v) => v,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    let formula_bias = scalar("inv_tikhonov_bias", &[Value::Scalar(0.01), Value::Scalar(1.0)]);
    assert_eq!(reading.bias, Some(formula_bias), "生产值必须来自公式求值器");
    let formula_bias_sq = scalar("inv_tikhonov_bias_sq", &[Value::Scalar(formula_bias)]);
    let formula_total = scalar(
        "inv_tikhonov_error",
        &[Value::Scalar(formula_bias_sq), Value::Scalar(0.001)],
    );
    assert_eq!(reading.total_error, Some(formula_total), "生产值必须来自公式求值器");
}

#[test]
fn decomposition_matches_independent_oracle_across_points() {
    // 独立手算：偏差 = λ^α 用 powf 直接求幂（不走 exp/log 合成），
    // 总误差 = 偏差² + 方差，逐点闭式真值，不取自被测实现。
    for (lambda, alpha, variance) in [
        (0.25f64, 2.0f64, 0.001f64),   // 偏差 = 1/16
        (0.5, 3.0, 0.01),              // 偏差 = 1/8
        (2.0, 0.5, 0.25),              // 偏差 = √2
        (10.0, 0.0, 1.0),              // 偏差 = 1（α=0）
        (0.01, 1.0, 0.001),            // 偏差 = 1/100
    ] {
        let reading = evaluate_invreg(&request(lambda, alpha, variance)).unwrap();
        assert_eq!(reading.status, "ready", "{reading:#?}");
        let bias_oracle = lambda.powf(alpha);
        let total_oracle = bias_oracle * bias_oracle + variance;
        let got_bias = reading.bias.unwrap();
        let got_total = reading.total_error.unwrap();
        assert!(
            (got_bias - bias_oracle).abs() <= 1e-12 * bias_oracle.abs().max(1.0),
            "λ={lambda} α={alpha}: got {got_bias}, 手算 oracle {bias_oracle}"
        );
        assert!(
            (got_total - total_oracle).abs() <= 1e-12 * total_oracle.abs().max(1.0),
            "λ={lambda} α={alpha}: got {got_total}, 手算 oracle {total_oracle}"
        );
    }
}

#[test]
fn out_of_domain_and_non_finite_facts_are_undetermined() {
    // 域外输入：λ ≤ 0 / α < 0 / 负方差 ⇒ undetermined，不补 0。
    for (lambda, alpha) in [(0.0f64, 1.0f64), (-1.0, 1.0), (0.01, -0.5)] {
        let err = bias(lambda, alpha).unwrap_err();
        assert!(matches!(err, InvRegError::Undetermined(_)), "λ={lambda} α={alpha} 应 undetermined，得 {err:?}");
    }
    assert!(matches!(bias(f64::NAN, 1.0), Err(InvRegError::Undetermined(_))));
    assert!(matches!(total_error(0.0001, -1.0), Err(InvRegError::Undetermined(_))));
    assert!(matches!(total_error(f64::INFINITY, 0.0), Err(InvRegError::Undetermined(_))));
    let err = evaluate_invreg(&request(0.01, 1.0, -0.001)).unwrap_err();
    assert!(matches!(err, InvRegError::Undetermined(_)), "负方差应 undetermined，得 {err:?}");
    // 非有限结果不得数值型 ready：exp(2·ln 1e300) 溢出 ⇒ 求值器拒绝 ⇒ undetermined。
    let err = bias(1e300, 2.0).unwrap_err();
    assert!(matches!(err, InvRegError::Undetermined(_)), "偏差溢出应 undetermined，得 {err:?}");
    // 偏差有限（≈1e200）但偏差平方溢出 ⇒ 同样 undetermined，不回退手写值。
    let err = evaluate_invreg(&request(1e100, 2.0, 1.0)).unwrap_err();
    assert!(matches!(err, InvRegError::Undetermined(_)), "偏差平方溢出应 undetermined，得 {err:?}");
}
