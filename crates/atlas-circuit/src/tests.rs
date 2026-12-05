//! K67 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::circuit::*;

fn request(depth: u32, width: u32, heads: u32, n: u32) -> CircuitRequest {
    serde_json::from_value(json!({
        "n": n, "depth": depth, "width": width, "heads": heads
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_circuit(&request(2, 4, 8, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["circuit_size_bound"].as_str(), Some("circuit_size"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("circuit_size").is_some(), "绑定的公式必须可解析");
    let formula_value = match lib.eval("circuit_size", &[Value::Scalar(2.0), Value::Scalar(4.0), Value::Scalar(8.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("circuit_size 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.circuit_size_bound, formula_value, "生产值必须来自公式求值器");
    assert_eq!(circuit_size_bound(1, 2, 3).unwrap(), 12.0);
}

#[test]
fn circuit_size_matches_independent_oracle_across_shapes() {
    for (depth, width, heads) in [(1u32, 1u32, 1u32), (2, 4, 8), (3, 5, 2), (6, 16, 4), (12, 64, 8)] {
        let reading = evaluate_circuit(&request(depth, width, heads, 1)).unwrap();
        let oracle = depth as f64 * width as f64 * width as f64 * heads as f64; // 独立手算 L·d²·h
        assert_eq!(reading.circuit_size_bound, oracle, "depth={depth} width={width} heads={heads}");
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_circuit(&request(2, 4, 8, 0)).unwrap_err();
    assert!(matches!(err, CircuitError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
}
