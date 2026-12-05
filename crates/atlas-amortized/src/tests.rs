//! K47 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::amortized::*;

fn request(costs_sum: f64, n: u32) -> AmortizedRequest {
    serde_json::from_value(json!({
        "n": n, "costs_sum": costs_sum
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_amortized(&request(10.0, 4)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["aggregate_amortized"].as_str(), Some("amortized_aggregate"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("amortized_aggregate").is_some(), "绑定的公式必须可解析");
    let formula_value = match lib
        .eval("amortized_aggregate", &[Value::Scalar(10.0), Value::Scalar(4.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("amortized_aggregate 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.aggregate_amortized, formula_value, "生产值必须来自公式求值器");
}

#[test]
fn aggregate_matches_independent_oracle_across_points() {
    // 独立手算闭式真值 Σc_i/n（全部取二进制可精确表示的点），不取自被测实现。
    for (costs_sum, n, oracle) in [
        (10.0, 4u32, 2.5),
        (0.0, 5, 0.0),
        (7.0, 2, 3.5),
        (9.0, 3, 3.0),
        (1.0, 8, 0.125),
        (1024.0, 16, 64.0),
    ] {
        let reading = evaluate_amortized(&request(costs_sum, n)).unwrap();
        assert_eq!(reading.status, "ready", "{reading:#?}");
        assert_eq!(reading.aggregate_amortized, oracle, "costs_sum={costs_sum} n={n}");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for bad in [-1.0, -0.5] {
        let err = evaluate_amortized(&request(bad, 4)).unwrap_err();
        assert!(matches!(err, AmortizedError::Undetermined(_)), "costs_sum={bad} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_amortized(&request(10.0, 0)).unwrap_err();
    assert!(matches!(err, AmortizedError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // NaN/Inf 无法经 JSON 抵达（serde_json 映成 null）；直接调函数验有限性守卫。
    assert!(matches!(aggregate_amortized(f64::NAN, 4), Err(AmortizedError::Undetermined(_))));
    assert!(matches!(aggregate_amortized(f64::INFINITY, 4), Err(AmortizedError::Undetermined(_))));
    // 绕过 validate 直接调量函数：n=0 由求值器如实拒绝（除零非有限），不得回退手写值。
    assert!(matches!(aggregate_amortized(10.0, 0), Err(AmortizedError::Undetermined(_))));
}
