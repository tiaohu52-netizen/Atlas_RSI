//! K46 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};

use crate::oracle::*;

fn approx(actual: f64, expected: f64, tol: f64) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "expected {expected}, got {actual} (tol {tol}, scale {scale})"
    );
}

fn request(epsilon: f64, kappa: Option<f64>, n: u32) -> OracleRequest {
    OracleRequest { n, epsilon, kappa }
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_oracle(&request(0.1, Some(100.0), 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["nonsmooth_lower_bound"].as_str(), Some("oracle_nonsmooth"));
    assert_eq!(bindings["smooth_lower_bound"].as_str(), Some("oracle_smooth"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("oracle_nonsmooth").is_some(), "绑定的公式必须可解析");
    assert!(lib.get("oracle_smooth").is_some(), "绑定的公式必须可解析");
    let nonsmooth = match lib.eval("oracle_nonsmooth", &[Value::Scalar(0.1)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("oracle_nonsmooth 应返回标量，得到 {other:?}"),
    };
    let smooth = match lib.eval("oracle_smooth", &[Value::Scalar(100.0), Value::Scalar(0.1)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("oracle_smooth 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.nonsmooth_lower_bound, nonsmooth, "生产值必须来自公式求值器");
    assert_eq!(reading.smooth_lower_bound, Some(smooth), "生产值必须来自公式求值器");
}

#[test]
fn oracle_bounds_match_independent_oracle_across_inputs() {
    for epsilon in [0.5, 0.1, 0.2, 1.0, 0.01] {
        let reading = evaluate_oracle(&request(epsilon, None, 1)).unwrap();
        let nonsmooth_oracle = 1.0 / (epsilon * epsilon); // 独立手算闭式真值
        approx(reading.nonsmooth_lower_bound, nonsmooth_oracle, 1e-12);
        assert_eq!(reading.smooth_lower_bound, None, "缺 κ 不报光滑下界");
        assert_eq!(reading.status, "ready");
    }
    for (kappa, epsilon) in [(1.0, 0.1), (100.0, 0.1), (4.0, 0.5), (100.0, 0.01)] {
        let reading = evaluate_oracle(&request(epsilon, Some(kappa), 1)).unwrap();
        let smooth_oracle = kappa.sqrt() * (1.0 / epsilon).ln(); // 独立手算闭式真值
        approx(reading.smooth_lower_bound.unwrap(), smooth_oracle, 1e-12);
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for bad in [0.0, -0.1] {
        let err = evaluate_oracle(&request(bad, None, 1)).unwrap_err();
        assert!(matches!(err, OracleError::Undetermined(_)), "epsilon={bad} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_oracle(&request(0.1, Some(0.5), 1)).unwrap_err();
    assert!(matches!(err, OracleError::Undetermined(_)), "κ<1 应 undetermined，得 {err:?}");
    let err = evaluate_oracle(&request(0.1, None, 0)).unwrap_err();
    assert!(matches!(err, OracleError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // NaN/Inf 无法经 JSON 抵达；直接调函数验有限性守卫。
    assert!(matches!(nonsmooth_lower_bound(f64::NAN), Err(OracleError::Undetermined(_))));
    assert!(matches!(smooth_lower_bound(f64::INFINITY, 0.1), Err(OracleError::Undetermined(_))));
    // 正有限 ε 但 1/ε² 溢出为非有限：求值器守住，如实 undetermined。
    assert!(matches!(nonsmooth_lower_bound(1e-200), Err(OracleError::Undetermined(_))));
}
