//! K91 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::query::*;

fn request(n: u32) -> QueryRequest {
    serde_json::from_value(json!({"n": n})).unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_query(&request(8)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["binary_search_queries"].as_str(), Some("query_binary_search"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("query_binary_search").is_some(), "绑定的公式必须可解析");
    let formula_queries = match lib.eval("query_binary_search", &[Value::Scalar(8.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("query_binary_search 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.binary_search_queries, formula_queries, "生产值必须来自公式求值器");
}

#[test]
fn binary_search_matches_independent_oracle_across_sizes() {
    // 2 的整数次幂：log₂n 就是指数，手算真值不依赖任何对数实现。
    for (n, oracle) in [(2u32, 1.0f64), (4, 2.0), (8, 3.0), (16, 4.0), (1024, 10.0)] {
        let reading = evaluate_query(&request(n)).unwrap();
        assert_eq!(reading.binary_search_queries, oracle, "n={n}");
        assert_eq!(reading.status, "ready");
    }
    // 非幂次：独立手算闭式 ln(n)/ln(2)。
    for n in [3u32, 5, 7, 100] {
        let reading = evaluate_query(&request(n)).unwrap();
        let oracle = (n as f64).ln() / 2.0f64.ln();
        assert_eq!(reading.binary_search_queries, oracle, "n={n}");
    }
}

#[test]
fn communication_bound_is_an_echo_not_a_computation() {
    // 现状是「给了 ε 就回显 n」的恒等回显。
    let with_epsilon: QueryRequest =
        serde_json::from_value(json!({"n": 8, "epsilon": 0.01})).unwrap();
    let reading = evaluate_query(&with_epsilon).unwrap();
    assert_eq!(reading.communication_lower_bound, Some(8.0));
    let reading = evaluate_query(&request(8)).unwrap();
    assert_eq!(reading.communication_lower_bound, None);
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for n in [0u32, 1] {
        let err = evaluate_query(&request(n)).unwrap_err();
        assert!(matches!(err, QueryError::Undetermined(_)), "n={n} 应 undetermined，得 {err:?}");
    }
}
