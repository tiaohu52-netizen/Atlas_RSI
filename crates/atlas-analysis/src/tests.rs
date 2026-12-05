//! K52 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::analysis::*;

fn request(states: u32, transitions: u32, n: u32) -> AnalysisRequest {
    serde_json::from_value(json!({
        "n": n, "states": states, "transitions": transitions
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_analysis(&request(10, 4, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["fixpoint_iteration_bound"].as_str(), Some("analysis_fixpoint_bound"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("analysis_fixpoint_bound").is_some(), "绑定的公式必须可解析");
    let formula_value = match lib.eval("analysis_fixpoint_bound", &[Value::Scalar(10.0), Value::Scalar(4.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("analysis_fixpoint_bound 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.fixpoint_iteration_bound, formula_value, "生产值必须来自公式求值器");
    // 公共函数现在返回 Result，直接调用也走公式求值器。
    assert_eq!(fixpoint_bound(2, 3).unwrap(), 6.0);
}

#[test]
fn fixpoint_bound_matches_independent_oracle_across_sizes() {
    for (states, transitions) in [(1u32, 1u32), (3, 7), (10, 4), (100, 250), (1000, 1000)] {
        let reading = evaluate_analysis(&request(states, transitions, 1)).unwrap();
        let oracle = states as f64 * transitions as f64; // 独立手算闭式真值，不取自被测实现
        assert_eq!(reading.fixpoint_iteration_bound, oracle, "states={states} transitions={transitions}");
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_analysis(&request(10, 4, 0)).unwrap_err();
    assert!(matches!(err, AnalysisError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
}
