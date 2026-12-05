//! K33 接入测试：闭式参照全部手算（LW 收缩强度、MP 上沿），独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::covshrink::*;

#[test]
fn shrinkage_laws_match_hand_values() {
    assert_eq!(shrinkage_intensity(1.0, 4.0).unwrap(), 0.25);
    assert_eq!(shrinkage_intensity(10.0, 4.0).unwrap(), 1.0);
    assert_eq!(mp_upper_edge(100, 100).unwrap(), 4.0);
    assert_eq!(mp_upper_edge(25, 100).unwrap(), 2.25);
    match shrinkage_intensity(1.0, 0.0) {
        Err(CovShrinkError::Undetermined(reason)) => {
            assert!(reason.contains("diff_sq_sum_invalid"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn nonlinear_is_honestly_undetermined() {
    let reading = evaluate_covshrink(
        &serde_json::from_value(json!({"variance_sum": 1.0, "diff_sq_sum": 4.0, "p": 100, "n": 100}))
            .unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.shrinkage_intensity, Some(0.25));
    assert_eq!(reading.mp_upper_edge, Some(4.0));

    let reading = evaluate_covshrink(
        &serde_json::from_value(json!({"request_nonlinear": true})).unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "undetermined", "{reading:#?}");
    assert!(reading
        .reason
        .unwrap()
        .contains("nonlinear_shrinkage_needs_spectrum"));
}

fn request(num: f64, den: f64, p: u32, n: u32) -> CovShrinkRequest {
    serde_json::from_value(json!({
        "variance_sum": num, "diff_sq_sum": den, "p": p, "n": n
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_covshrink(&request(1.0, 4.0, 100, 100)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["shrinkage_intensity"].as_str(), Some("covshrink_lw_intensity"));
    assert_eq!(bindings["mp_upper_edge"].as_str(), Some("covshrink_mp_edge"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("covshrink_lw_intensity").is_some(), "绑定的公式必须可解析");
    assert!(lib.get("covshrink_mp_edge").is_some(), "绑定的公式必须可解析");
    let lw = match lib.eval("covshrink_lw_intensity", &[Value::Scalar(1.0), Value::Scalar(4.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("covshrink_lw_intensity 应返回标量，得到 {other:?}"),
    };
    let mp = match lib.eval("covshrink_mp_edge", &[Value::Scalar(100.0), Value::Scalar(100.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("covshrink_mp_edge 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.shrinkage_intensity, Some(lw), "生产值必须来自公式求值器");
    assert_eq!(reading.mp_upper_edge, Some(mp), "生产值必须来自公式求值器");
}

#[test]
fn shrinkage_matches_independent_oracle_across_inputs() {
    for (num, den) in [(1.0, 4.0), (10.0, 4.0), (0.0, 5.0), (3.0, 3.0), (2.5, 10.0)] {
        let reading = evaluate_covshrink(&request(num, den, 4, 100)).unwrap();
        let oracle = (num / den).min(1.0); // 独立手算 LW 强度，不取自被测实现
        assert_eq!(reading.shrinkage_intensity, Some(oracle), "num={num} den={den}");
    }
    for (p, n) in [(100u32, 100u32), (25, 100), (1, 4), (400, 100), (9, 16)] {
        let reading = evaluate_covshrink(&request(1.0, 4.0, p, n)).unwrap();
        let ratio = (p as f64 / n as f64).sqrt();
        let oracle = (1.0 + ratio) * (1.0 + ratio); // 独立手算 MP 上沿
        assert_eq!(reading.mp_upper_edge, Some(oracle), "p={p} n={n}");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    // 分母 ≤ 0 / 分子负 / 非有限 ⇒ undetermined（NaN 不经 JSON，直接调标量函数）。
    assert!(matches!(shrinkage_intensity(1.0, 0.0), Err(CovShrinkError::Undetermined(_))));
    assert!(matches!(shrinkage_intensity(1.0, -2.0), Err(CovShrinkError::Undetermined(_))));
    assert!(matches!(shrinkage_intensity(-1.0, 4.0), Err(CovShrinkError::Undetermined(_))));
    assert!(matches!(shrinkage_intensity(1.0, f64::NAN), Err(CovShrinkError::Undetermined(_))));
    assert!(matches!(mp_upper_edge(0, 100), Err(CovShrinkError::Undetermined(_))));
    assert!(matches!(mp_upper_edge(100, 0), Err(CovShrinkError::Undetermined(_))));
}
