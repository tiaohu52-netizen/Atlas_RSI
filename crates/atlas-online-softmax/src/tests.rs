//! K72 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::onlinesoftmax::*;

fn request(updates: u32, unit_roundoff: f64, n: u32) -> OnlineSoftmaxRequest {
    serde_json::from_value(json!({"n": n, "updates": updates, "unit_roundoff": unit_roundoff})).unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_onlinesoftmax(&request(8, 1e-16, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["roundoff_growth"].as_str(), Some("onlinesoftmax_roundoff"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("onlinesoftmax_roundoff").is_some(), "绑定的公式必须可解析");
    let formula_growth = match lib
        .eval("onlinesoftmax_roundoff", &[Value::Scalar(8.0), Value::Scalar(1e-16)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("onlinesoftmax_roundoff 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.roundoff_growth, formula_growth, "生产值必须来自公式求值器");
}

#[test]
fn roundoff_matches_independent_oracle_across_inputs() {
    for updates in [1u32, 8, 64, 1024] {
        for unit_roundoff in [1e-16f64, 1e-7] {
            let reading = evaluate_onlinesoftmax(&request(updates, unit_roundoff, 1)).unwrap();
            let oracle = updates as f64 * unit_roundoff; // 独立手算闭式真值
            assert_eq!(reading.roundoff_growth, oracle, "updates={updates} u={unit_roundoff}");
            assert_eq!(reading.status, "ready");
        }
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for bad in [0.0f64, -1e-16] {
        let err = evaluate_onlinesoftmax(&request(8, bad, 1)).unwrap_err();
        assert!(matches!(err, OnlineSoftmaxError::Undetermined(_)), "u={bad} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_onlinesoftmax(&request(8, 1e-16, 0)).unwrap_err();
    assert!(matches!(err, OnlineSoftmaxError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // NaN 无法经 JSON 抵达（serde_json 映成 null）；直接调 roundoff_growth 验有限性守卫。
    assert!(matches!(roundoff_growth(8, f64::NAN), Err(OnlineSoftmaxError::Undetermined(_))));
}
