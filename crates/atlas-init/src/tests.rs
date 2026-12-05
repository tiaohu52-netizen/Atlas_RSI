//! K73 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::init::*;

fn request(fan_in: u32, fan_out: u32, n: u32) -> InitRequest {
    serde_json::from_value(json!({
        "n": n, "fan_in": fan_in, "fan_out": fan_out
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_init(&request(4, 8, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["xavier_variance"].as_str(), Some("init_xavier_variance"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("init_xavier_variance").is_some(), "绑定的公式必须可解析");
    let formula_var = match lib.eval("init_xavier_variance", &[Value::Scalar(4.0), Value::Scalar(8.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("init_xavier_variance 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.xavier_variance, formula_var, "生产值必须来自公式求值器");
}

#[test]
fn xavier_variance_matches_independent_oracle_across_fans() {
    for (fan_in, fan_out) in [(1u32, 1u32), (4, 8), (2, 2), (100, 300), (7, 3)] {
        let reading = evaluate_init(&request(fan_in, fan_out, 1)).unwrap();
        let oracle = 2.0 / (fan_in as f64 + fan_out as f64); // 独立手算闭式真值，不取自被测实现
        assert_eq!(reading.xavier_variance, oracle, "fan_in={fan_in} fan_out={fan_out}");
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for (fan_in, fan_out) in [(0u32, 8u32), (4, 0), (0, 0)] {
        let err = evaluate_init(&request(fan_in, fan_out, 1)).unwrap_err();
        assert!(matches!(err, InitError::Undetermined(_)), "fan_in={fan_in} fan_out={fan_out} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_init(&request(4, 8, 0)).unwrap_err();
    assert!(matches!(err, InitError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
}
