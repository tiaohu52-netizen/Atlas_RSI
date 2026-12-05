//! K51 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::appcount::*;

fn approx(actual: f64, expected: f64, tol: f64) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "expected {expected}, got {actual} (tol {tol}, scale {scale})"
    );
}

fn request(epsilon: f64, delta: f64, n: u32) -> AppCountRequest {
    serde_json::from_value(json!({
        "n": n, "epsilon": epsilon, "delta": delta
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_appcount(&request(0.1, 0.05, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["sample_size"].as_str(), Some("appcount_sample_size"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("appcount_sample_size").is_some(), "绑定的公式必须可解析");
    let formula_size = match lib.eval("appcount_sample_size", &[Value::Scalar(0.1), Value::Scalar(0.05)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("appcount_sample_size 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.sample_size, formula_size, "生产值必须来自公式求值器");
}

#[test]
fn sample_size_matches_independent_oracle_across_points() {
    // 独立手算闭式：size = 1/(ε²δ)；期望值逐点手算，不取自被测实现。
    // ε=0.1,δ=0.05 → 1/0.0005 = 2000；ε=0.5,δ=0.5 → 1/0.125 = 8；
    // ε=0.2,δ=0.1 → 1/0.004 = 250；ε=0.01,δ=0.01 → 1/1e-6 = 1e6；ε=2,δ=0.25 → 1/1 = 1。
    for (epsilon, delta, oracle) in [
        (0.1f64, 0.05f64, 2000.0f64),
        (0.5, 0.5, 8.0),
        (0.2, 0.1, 250.0),
        (0.01, 0.01, 1_000_000.0),
        (2.0, 0.25, 1.0),
    ] {
        let reading = evaluate_appcount(&request(epsilon, delta, 1)).unwrap();
        approx(reading.sample_size, oracle, 1e-12);
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for bad_epsilon in [0.0f64, -0.1] {
        let err = evaluate_appcount(&request(bad_epsilon, 0.05, 1)).unwrap_err();
        assert!(matches!(err, AppCountError::Undetermined(_)), "epsilon={bad_epsilon} 应 undetermined，得 {err:?}");
    }
    for bad_delta in [0.0f64, 1.0, -0.5, 1.5] {
        let err = evaluate_appcount(&request(0.1, bad_delta, 1)).unwrap_err();
        assert!(matches!(err, AppCountError::Undetermined(_)), "delta={bad_delta} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_appcount(&request(0.1, 0.05, 0)).unwrap_err();
    assert!(matches!(err, AppCountError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // 非有限值无法经 JSON 抵达（serde_json 映成 null）；直接构造请求/调函数验有限性守卫。
    let inf = AppCountRequest { n: 1, epsilon: f64::INFINITY, delta: 0.05 };
    assert!(matches!(evaluate_appcount(&inf), Err(AppCountError::Undetermined(_))));
    assert!(matches!(sample_size(f64::NAN, 0.05), Err(AppCountError::Undetermined(_))));
    assert!(matches!(sample_size(0.1, f64::NAN), Err(AppCountError::Undetermined(_))));
}
