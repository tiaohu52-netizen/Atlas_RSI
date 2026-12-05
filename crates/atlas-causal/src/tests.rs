//! K89 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::causal::*;

fn request(parents: u32, n: u32) -> CausalRequest {
    serde_json::from_value(json!({
        "n": n, "parents": parents, "identifiable": true
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_causal(&request(3, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["adjustment_terms"].as_str(), Some("causal_adjustment_terms"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("causal_adjustment_terms").is_some(), "绑定的公式必须可解析");
    let formula_value = match lib.eval("causal_adjustment_terms", &[Value::Scalar(3.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("causal_adjustment_terms 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.adjustment_terms, formula_value, "生产值必须来自公式求值器");
    assert_eq!(adjustment_terms(5).unwrap(), 5.0);
}

#[test]
fn adjustment_terms_matches_independent_oracle_across_sizes() {
    for parents in [0u32, 1, 3, 7, 100, 4096] {
        let reading = evaluate_causal(&request(parents, 1)).unwrap();
        let oracle = parents as f64; // 独立手算：调整公式项数 = 父集数（leading 阶）
        assert_eq!(reading.adjustment_terms, oracle, "parents={parents}");
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_causal(&request(3, 0)).unwrap_err();
    assert!(matches!(err, CausalError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
}
