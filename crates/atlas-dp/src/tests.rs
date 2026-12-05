//! K88 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::dp::*;

fn approx(actual: f64, expected: f64, tol: f64) {
    let scale = expected.abs().max(1.0);
    assert!((actual - expected).abs() <= tol * scale, "expected {expected}, got {actual} (tol {tol})");
}

fn request(steps: u32, epsilon: f64, delta: f64, n: u32) -> DpRequest {
    serde_json::from_value(json!({
        "n": n, "steps": steps, "epsilon": epsilon, "delta": delta
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_dp(&request(10, 0.1, 0.05, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["basic_composition"].as_str(), Some("dp_basic_composition"));
    assert_eq!(bindings["advanced_composition"].as_str(), Some("dp_advanced_composition"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("dp_basic_composition").is_some(), "绑定的公式必须可解析");
    assert!(lib.get("dp_advanced_composition").is_some(), "绑定的公式必须可解析");
    let basic = match lib.eval("dp_basic_composition", &[Value::Scalar(10.0), Value::Scalar(0.1)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("dp_basic_composition 应返回标量，得到 {other:?}"),
    };
    let advanced = match lib.eval("dp_advanced_composition", &[Value::Scalar(10.0), Value::Scalar(0.1), Value::Scalar(0.05)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("dp_advanced_composition 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.basic_composition, basic, "生产值必须来自公式求值器");
    assert_eq!(reading.advanced_composition, advanced, "生产值必须来自公式求值器");
}

#[test]
fn composition_matches_independent_oracle_across_inputs() {
    for (steps, epsilon, delta) in [(10u32, 0.1, 0.05), (1, 0.5, 0.01), (100, 0.2, 0.001), (50, 1.0, 0.1), (7, 0.0, 0.2)] {
        let reading = evaluate_dp(&request(steps, epsilon, delta, 1)).unwrap();
        let basic_oracle = steps as f64 * epsilon; // 独立手算 k·ε
        let advanced_oracle = (steps as f64 * (1.0 / delta).ln()).sqrt() * epsilon; // 独立手算 √(k·ln(1/δ))·ε
        approx(reading.basic_composition, basic_oracle, 1e-12);
        approx(reading.advanced_composition, advanced_oracle, 1e-12);
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_dp(&request(10, -0.1, 0.05, 1)).unwrap_err();
    assert!(matches!(err, DpError::Undetermined(_)), "ε<0 应 undetermined，得 {err:?}");
    for bad_delta in [0.0, 1.0, -0.1, 1.5] {
        let err = evaluate_dp(&request(10, 0.1, bad_delta, 1)).unwrap_err();
        assert!(matches!(err, DpError::Undetermined(_)), "delta={bad_delta} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_dp(&request(10, 0.1, 0.05, 0)).unwrap_err();
    assert!(matches!(err, DpError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // NaN 无法经 JSON 抵达（serde_json 映成 null）；直接调标量函数验有限性守卫。
    assert!(matches!(basic_composition(10, f64::NAN), Err(DpError::Undetermined(_))));
    assert!(matches!(advanced_composition(10, 0.1, f64::NAN), Err(DpError::Undetermined(_))));
}
