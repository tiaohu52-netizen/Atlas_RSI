//! K80 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::ntk::*;

fn request(lambda_min: f64, t: f64, n: u32) -> NtkRequest {
    serde_json::from_value(json!({"n": n, "lambda_min": lambda_min, "t": t})).unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_ntk(&request(0.5, 2.0, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["convergence_factor"].as_str(), Some("ntk_convergence"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("ntk_convergence").is_some(), "绑定的公式必须可解析");
    let formula_factor = match lib
        .eval("ntk_convergence", &[Value::Scalar(0.5), Value::Scalar(2.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("ntk_convergence 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.convergence_factor, formula_factor, "生产值必须来自公式求值器");
}

#[test]
fn convergence_matches_independent_oracle_across_inputs() {
    for (lambda_min, t) in [(0.5f64, 2.0f64), (1.0, 0.0), (2.0, 3.0), (0.1, 0.25)] {
        let reading = evaluate_ntk(&request(lambda_min, t, 1)).unwrap();
        let oracle = (-(lambda_min * t)).exp(); // 独立手算闭式真值，不取自被测实现
        assert_eq!(reading.convergence_factor, oracle, "lambda_min={lambda_min} t={t}");
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for bad in [0.0f64, -1.0] {
        let err = evaluate_ntk(&request(bad, 2.0, 1)).unwrap_err();
        assert!(matches!(err, NtkError::Undetermined(_)), "lambda_min={bad} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_ntk(&request(0.5, -1.0, 1)).unwrap_err();
    assert!(matches!(err, NtkError::Undetermined(_)), "t<0 应 undetermined，得 {err:?}");
    let err = evaluate_ntk(&request(0.5, 2.0, 0)).unwrap_err();
    assert!(matches!(err, NtkError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // NaN 无法经 JSON 抵达（serde_json 映成 null）；直接调 convergence_factor 验有限性守卫。
    assert!(matches!(convergence_factor(f64::NAN, 1.0), Err(NtkError::Undetermined(_))));
    assert!(matches!(convergence_factor(1.0, f64::INFINITY), Err(NtkError::Undetermined(_))));
}
