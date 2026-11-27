//! K82 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::jacspec::*;

fn approx(actual: f64, expected: f64, tol: f64) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "expected {expected}, got {actual} (tol {tol}, scale {scale})"
    );
}

fn request(sigma_max: f64, n: u32) -> JacSpecRequest {
    serde_json::from_value(json!({
        "n": n, "sigma_max": sigma_max
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_jacspec(&request(1.2, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["deviation"].as_str(), Some("jacspec_deviation"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("jacspec_deviation").is_some(), "绑定的公式必须可解析");
    let formula_dev = match lib.eval("jacspec_deviation", &[Value::Scalar(1.2)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("jacspec_deviation 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.deviation, formula_dev, "生产值必须来自公式求值器");
}

#[test]
fn deviation_matches_independent_oracle_across_sigmas() {
    for sigma in [0.5, 0.999, 1.0, 1.001, 1.2, 2.0] {
        let reading = evaluate_jacspec(&request(sigma, 1)).unwrap();
        let oracle = (sigma - 1.0).abs(); // 独立手算闭式真值，不取自被测实现
        assert_eq!(reading.deviation, oracle, "sigma={sigma}");
        assert_eq!(reading.isometric, oracle < 1e-3, "sigma={sigma}");
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for bad in [0.0, -1.0] {
        let err = evaluate_jacspec(&request(bad, 1)).unwrap_err();
        assert!(matches!(err, JacSpecError::Undetermined(_)), "sigma={bad} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_jacspec(&request(1.0, 0)).unwrap_err();
    assert!(matches!(err, JacSpecError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // NaN/Inf 无法经 JSON 抵达（serde_json 映成 null）；直接调 deviation 验有限性守卫。
    assert!(matches!(deviation(f64::NAN), Err(JacSpecError::Undetermined(_))));
    assert!(matches!(deviation(f64::INFINITY), Err(JacSpecError::Undetermined(_))));
}
