//! K55 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::modelcheck::*;

fn request(states: u32, formula_len: u32, n: u32) -> ModelCheckRequest {
    serde_json::from_value(json!({"n": n, "states": states, "formula_len": formula_len})).unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_modelcheck(&request(10, 3, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["ctl_complexity"].as_str(), Some("modelcheck_ctl"));
    assert_eq!(bindings["state_exploration_bound"].as_str(), Some("modelcheck_ctl"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("modelcheck_ctl").is_some(), "绑定的公式必须可解析");
    let formula_ctl = match lib
        .eval("modelcheck_ctl", &[Value::Scalar(10.0), Value::Scalar(3.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("modelcheck_ctl 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.ctl_complexity, formula_ctl, "生产值必须来自公式求值器");
    assert_eq!(reading.state_exploration_bound, formula_ctl, "同值别名也必须来自同一条公式");
}

#[test]
fn ctl_complexity_matches_independent_oracle_across_sizes() {
    for (states, formula_len) in [(1u32, 1u32), (10, 3), (7, 9), (100, 12)] {
        let reading = evaluate_modelcheck(&request(states, formula_len, 1)).unwrap();
        let oracle = states as f64 * formula_len as f64; // 独立手算闭式真值
        assert_eq!(reading.ctl_complexity, oracle, "states={states} formula_len={formula_len}");
        assert_eq!(reading.state_exploration_bound, oracle);
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_modelcheck(&request(10, 3, 0)).unwrap_err();
    assert!(matches!(err, ModelCheckError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
}
