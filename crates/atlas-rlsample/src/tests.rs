//! K85 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::rlsample::*;

fn approx(actual: f64, expected: f64, tol: f64) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "expected {expected}, got {actual} (tol {tol}, scale {scale})"
    );
}

fn request(states: u32, actions: u32, horizon: u32, epsilon: f64, n: u32) -> RlSampleRequest {
    serde_json::from_value(json!({
        "n": n, "states": states, "actions": actions, "horizon": horizon, "epsilon": epsilon
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_rlsample(&request(4, 2, 10, 0.1, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(
        bindings["sample_complexity"].as_str(),
        Some("rlsample_complexity")
    );
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("rlsample_complexity").is_some(), "绑定的公式必须可解析");
    let args = [
        Value::Scalar(4.0),
        Value::Scalar(2.0),
        Value::Scalar(10.0),
        Value::Scalar(0.1),
    ];
    let formula_value = match lib.eval("rlsample_complexity", &args).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("rlsample_complexity 应返回标量，得到 {other:?}"),
    };
    assert_eq!(
        reading.sample_complexity, formula_value,
        "生产值必须来自公式求值器"
    );
}

#[test]
fn sample_complexity_matches_independent_oracle() {
    for (s, a, h, eps) in [
        (4u32, 2u32, 10u32, 0.1f64),
        (5, 5, 20, 0.25),
        (1, 1, 1, 1.0),
        (3, 4, 7, 0.5),
    ] {
        let reading = evaluate_rlsample(&request(s, a, h, eps, 1)).unwrap();
        // 独立手算闭式真值 S·A·H/ε²，不取自被测实现。
        let oracle = (s as f64) * (a as f64) * (h as f64) / (eps * eps);
        approx(reading.sample_complexity, oracle, 1e-12);
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for bad in [(0u32, 2u32, 10u32), (4, 0, 10), (4, 2, 0)] {
        let err = evaluate_rlsample(&request(bad.0, bad.1, bad.2, 0.1, 1)).unwrap_err();
        assert!(matches!(err, RlSampleError::Undetermined(_)), "{bad:?} ⇒ {err:?}");
        assert!(err.reason().contains("dimension_zero"), "{err:?}");
    }
    for eps in [0.0f64, -0.1, f64::NAN, f64::INFINITY] {
        let err = sample_complexity(4, 2, 10, eps).unwrap_err();
        assert!(matches!(err, RlSampleError::Undetermined(_)), "ε={eps} ⇒ {err:?}");
    }
    let err = evaluate_rlsample(&request(4, 2, 10, 0.1, 0)).unwrap_err();
    assert!(matches!(err, RlSampleError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
}
