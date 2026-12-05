//! K87 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};

use crate::stationary::*;

fn approx(actual: f64, expected: f64, tol: f64) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "expected {expected}, got {actual} (tol {tol}, scale {scale})"
    );
}

fn request(epsilon: f64, convex: Option<bool>, n: u32) -> StationaryRequest {
    StationaryRequest { n, epsilon, convex }
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let lib = library();
    assert!(lib.get("stationary_nonconvex").is_some(), "绑定的公式必须可解析");
    assert!(lib.get("stationary_convex").is_some(), "绑定的公式必须可解析");
    // 非凸（缺省）绑定 stationary_nonconvex。
    let reading = evaluate_stationary(&request(0.1, None, 1)).unwrap();
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    assert_eq!(reading.provenance["formula_bindings"]["stationary_bound"].as_str(), Some("stationary_nonconvex"));
    let nonconvex = match lib.eval("stationary_nonconvex", &[Value::Scalar(0.1)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("stationary_nonconvex 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.stationary_bound, nonconvex, "生产值必须来自公式求值器");
    // 凸绑定 stationary_convex。
    let reading = evaluate_stationary(&request(0.1, Some(true), 1)).unwrap();
    assert_eq!(reading.provenance["formula_bindings"]["stationary_bound"].as_str(), Some("stationary_convex"));
    let convex = match lib.eval("stationary_convex", &[Value::Scalar(0.1)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("stationary_convex 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.stationary_bound, convex, "生产值必须来自公式求值器");
}

#[test]
fn stationary_bound_matches_independent_oracle_across_epsilons() {
    for epsilon in [0.5, 0.1, 0.2, 1.0] {
        let nonconvex = evaluate_stationary(&request(epsilon, Some(false), 1)).unwrap();
        approx(nonconvex.stationary_bound, 1.0 / (epsilon * epsilon), 1e-12); // 独立手算闭式真值
        assert_eq!(nonconvex.status, "ready");
        let convex = evaluate_stationary(&request(epsilon, Some(true), 1)).unwrap();
        approx(convex.stationary_bound, 1.0 / epsilon, 1e-12); // 独立手算闭式真值
        assert_eq!(convex.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for bad in [0.0, -0.1] {
        let err = evaluate_stationary(&request(bad, None, 1)).unwrap_err();
        assert!(matches!(err, StationaryError::Undetermined(_)), "epsilon={bad} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_stationary(&request(0.1, None, 0)).unwrap_err();
    assert!(matches!(err, StationaryError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // NaN/Inf 无法经 JSON 抵达；直接调函数验有限性守卫。
    assert!(matches!(stationary_bound(f64::NAN, false), Err(StationaryError::Undetermined(_))));
    assert!(matches!(stationary_bound(f64::INFINITY, true), Err(StationaryError::Undetermined(_))));
    // 正有限 ε 但 1/ε² 溢出为非有限：求值器守住，如实 undetermined。
    assert!(matches!(stationary_bound(1e-200, false), Err(StationaryError::Undetermined(_))));
}
