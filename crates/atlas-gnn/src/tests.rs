//! K94 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::gnn::*;

fn request(nodes: u32, layers: u32, n: u32) -> GnnRequest {
    serde_json::from_value(json!({"n": n, "nodes": nodes, "layers": layers})).unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_gnn(&request(5, 3, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["wl_rounds_bound"].as_str(), Some("gnn_wl_rounds"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("gnn_wl_rounds").is_some(), "绑定的公式必须可解析");
    let formula_wl = match lib.eval("gnn_wl_rounds", &[Value::Scalar(5.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("gnn_wl_rounds 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.wl_rounds_bound, formula_wl, "生产值必须来自公式求值器");
}

#[test]
fn wl_rounds_matches_independent_oracle_across_sizes() {
    for nodes in [2u32, 3, 5, 17, 100] {
        let reading = evaluate_gnn(&request(nodes, 3, 1)).unwrap();
        let oracle = nodes as f64 - 1.0; // 独立手算闭式真值，不取自被测实现
        assert_eq!(reading.wl_rounds_bound, oracle, "nodes={nodes}");
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for nodes in [0u32, 1] {
        let err = evaluate_gnn(&request(nodes, 3, 1)).unwrap_err();
        assert!(matches!(err, GnnError::Undetermined(_)), "nodes={nodes} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_gnn(&request(5, 3, 0)).unwrap_err();
    assert!(matches!(err, GnnError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
}
