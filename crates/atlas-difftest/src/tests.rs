//! K66 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::difftest::*;

fn approx(actual: f64, expected: f64, tol: f64) {
    let scale = expected.abs().max(1.0);
    assert!((actual - expected).abs() <= tol * scale, "expected {expected}, got {actual} (tol {tol})");
}

fn request(delta: f64, p: f64, n: u32) -> DiffTestRequest {
    serde_json::from_value(json!({
        "n": n, "delta": delta, "p": p
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_difftest(&request(0.05, 0.1, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["sample_size"].as_str(), Some("difftest_samples"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("difftest_samples").is_some(), "绑定的公式必须可解析");
    let formula_value = match lib.eval("difftest_samples", &[Value::Scalar(0.05), Value::Scalar(0.1)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("difftest_samples 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.sample_size, formula_value, "生产值必须来自公式求值器");
}

#[test]
fn sample_size_matches_independent_oracle_across_inputs() {
    for (delta, p) in [(0.05, 0.1), (0.01, 0.2), (0.5, 0.05), (0.001, 0.3), (0.2, 1.0)] {
        let reading = evaluate_difftest(&request(delta, p, 1)).unwrap();
        let oracle = (1.0 / delta).ln() / p; // 独立手算 log(1/δ)/p，不取自被测实现
        approx(reading.sample_size, oracle, 1e-12);
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for bad_delta in [0.0, 1.0, -0.1, 1.5] {
        let err = evaluate_difftest(&request(bad_delta, 0.1, 1)).unwrap_err();
        assert!(matches!(err, DiffTestError::Undetermined(_)), "delta={bad_delta} 应 undetermined，得 {err:?}");
    }
    for bad_p in [0.0, -0.1] {
        let err = evaluate_difftest(&request(0.05, bad_p, 1)).unwrap_err();
        assert!(matches!(err, DiffTestError::Undetermined(_)), "p={bad_p} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_difftest(&request(0.05, 0.1, 0)).unwrap_err();
    assert!(matches!(err, DiffTestError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // NaN 无法经 JSON 抵达（serde_json 映成 null）；直接调 sample_size 验有限性守卫。
    assert!(matches!(sample_size(f64::NAN, 0.1), Err(DiffTestError::Undetermined(_))));
    assert!(matches!(sample_size(0.05, f64::NAN), Err(DiffTestError::Undetermined(_))));
}
