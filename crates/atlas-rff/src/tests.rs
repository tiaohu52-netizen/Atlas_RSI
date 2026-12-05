//! K76 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::rff::*;

fn request(features: u32, n: u32) -> RffRequest {
    serde_json::from_value(json!({"n": n, "features": features})).unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_rff(&request(16, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["error_bound"].as_str(), Some("rff_error"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("rff_error").is_some(), "绑定的公式必须可解析");
    let formula_value = match lib.eval("rff_error", &[Value::Scalar(16.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("rff_error 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.error_bound, formula_value, "生产值必须来自公式求值器");
}

#[test]
fn error_bound_matches_independent_oracle_across_dimensions() {
    for features in [1u32, 4, 16, 64, 100] {
        let reading = evaluate_rff(&request(features, 1)).unwrap();
        // 独立手算闭式真值 1/√D，不取自被测实现。
        let oracle = 1.0 / (features as f64).sqrt();
        assert_eq!(reading.error_bound, oracle, "features={features}");
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_rff(&request(0, 1)).unwrap_err();
    assert!(matches!(err, RffError::Undetermined(_)), "{err:?}");
    assert!(err.reason().contains("features_zero"), "{err:?}");
    let err = evaluate_rff(&request(16, 0)).unwrap_err();
    assert!(matches!(err, RffError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
}
