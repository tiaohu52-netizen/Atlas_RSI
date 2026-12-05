//! K57 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::rewrite::*;

fn request(rules: u32, terminating: bool, n: u32) -> RewriteRequest {
    serde_json::from_value(json!({
        "n": n, "rules": rules, "terminating": terminating
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_rewrite(&request(4, true, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["critical_pairs_bound"].as_str(), Some("rewrite_critical_pairs"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("rewrite_critical_pairs").is_some(), "绑定的公式必须可解析");
    let formula_value = match lib
        .eval("rewrite_critical_pairs", &[Value::Scalar(4.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("rewrite_critical_pairs 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.critical_pairs_bound, formula_value, "生产值必须来自公式求值器");
}

#[test]
fn critical_pairs_matches_independent_oracle_across_points() {
    // 独立手算：临界对数上界 = 规则数的平方（每对规则至多一个临界对），逐点整数真值。
    for (rules, oracle) in [
        (0u32, 0.0f64),
        (1, 1.0),
        (4, 16.0),
        (5, 25.0),
        (9, 81.0),
        (12, 144.0),
    ] {
        let reading = evaluate_rewrite(&request(rules, true, 1)).unwrap();
        assert_eq!(reading.status, "ready", "{reading:#?}");
        assert_eq!(reading.critical_pairs_bound, oracle, "rules={rules}");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_rewrite(&request(4, true, 0)).unwrap_err();
    assert!(matches!(err, RewriteError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
}
