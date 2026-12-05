//! K79 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::qtrain::*;

fn approx(actual: f64, expected: f64, tol: f64) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "expected {expected}, got {actual} (tol {tol}, scale {scale})"
    );
}

fn request(step: f64, variance: f64, n: u32) -> QTrainRequest {
    serde_json::from_value(json!({"n": n, "step": step, "variance": variance})).unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_qtrain(&request(0.1, 2.0, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["gradient_bias"].as_str(), Some("qtrain_bias"));
    assert_eq!(bindings["error_propagation"].as_str(), Some("qtrain_propagation"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("qtrain_bias").is_some(), "绑定的公式必须可解析");
    assert!(lib.get("qtrain_propagation").is_some(), "绑定的公式必须可解析");
    let formula_bias = match lib.eval("qtrain_bias", &[Value::Scalar(0.1)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("qtrain_bias 应返回标量，得到 {other:?}"),
    };
    let formula_propagation = match lib
        .eval("qtrain_propagation", &[Value::Scalar(2.0), Value::Scalar(0.1)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("qtrain_propagation 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.gradient_bias, formula_bias, "生产值必须来自公式求值器");
    assert_eq!(reading.error_propagation, formula_propagation, "生产值必须来自公式求值器");
}

#[test]
fn closed_forms_match_independent_oracles_across_inputs() {
    for (step, variance) in [(0.1f64, 2.0f64), (0.5, 1.0), (2.0, 0.0), (0.25, 4.0)] {
        let reading = evaluate_qtrain(&request(step, variance, 1)).unwrap();
        // 独立手算闭式真值，不取自被测实现
        approx(reading.gradient_bias, step * step, 1e-12);
        approx(reading.error_propagation, variance * step * step, 1e-12);
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for bad in [0.0f64, -0.1] {
        let err = evaluate_qtrain(&request(bad, 2.0, 1)).unwrap_err();
        assert!(matches!(err, QTrainError::Undetermined(_)), "step={bad} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_qtrain(&request(0.1, -1.0, 1)).unwrap_err();
    assert!(matches!(err, QTrainError::Undetermined(_)), "variance<0 应 undetermined，得 {err:?}");
    let err = evaluate_qtrain(&request(0.1, 2.0, 0)).unwrap_err();
    assert!(matches!(err, QTrainError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // NaN 无法经 JSON 抵达（serde_json 映成 null）；直接调 gradient_bias 验有限性守卫。
    assert!(matches!(gradient_bias(f64::NAN), Err(QTrainError::Undetermined(_))));
}
