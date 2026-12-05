//! K81 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::actsparsity::*;

fn request(rate: f64, neurons: u32, n: u32) -> ActSparseRequest {
    serde_json::from_value(json!({
        "n": n, "activation_rate": rate, "neurons": neurons
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_actsparsity(&request(0.2, 100, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["sparsity"].as_str(), Some("actsparsity_rate"));
    assert_eq!(bindings["dead_neuron_count"].as_str(), Some("actsparsity_dead_neurons"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("actsparsity_rate").is_some(), "绑定的公式必须可解析");
    assert!(lib.get("actsparsity_dead_neurons").is_some(), "绑定的公式必须可解析");
    let formula_sp = match lib.eval("actsparsity_rate", &[Value::Scalar(0.2)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("actsparsity_rate 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.sparsity, formula_sp, "生产值必须来自公式求值器");
}

#[test]
fn sparsity_matches_independent_oracle_across_rates() {
    for rate in [0.0, 0.2, 0.5, 0.9, 1.0] {
        let reading = evaluate_actsparsity(&request(rate, 10, 1)).unwrap();
        let oracle = 1.0 - rate; // 独立手算闭式真值，不取自被测实现
        assert_eq!(reading.sparsity, oracle, "rate={rate}");
        assert_eq!(reading.dead_neuron_count, oracle * 10.0, "rate={rate}");
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for bad in [1.5, -0.1] {
        let err = evaluate_actsparsity(&request(bad, 100, 1)).unwrap_err();
        assert!(matches!(err, ActSparseError::Undetermined(_)), "rate={bad} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_actsparsity(&request(0.2, 100, 0)).unwrap_err();
    assert!(matches!(err, ActSparseError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // NaN 无法经 JSON 抵达（serde_json 映成 null）；直接调 sparsity 验有限性守卫。
    assert!(matches!(sparsity(f64::NAN), Err(ActSparseError::Undetermined(_))));
}
