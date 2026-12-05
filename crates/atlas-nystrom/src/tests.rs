//! K21 接入测试：闭式参照全部手算（Nyström 界、RFF JL 界），独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::nystrom::*;

#[test]
fn nystrom_bounds_match_hand_values() {
    // n=100, k=10, tail=5 ⇒ (1+10)·5 = 55。
    assert_eq!(baseline_error_sq_bound(5.0, 100, 10).unwrap(), 55.0);
    // 含杠杆值 Σℓ²=2 ⇒ 55 + 10·2 = 75。
    assert_eq!(leverage_error_sq_bound(5.0, 2.0, 100, 10).unwrap(), 75.0);
    assert_eq!(rff_failure_probability(100, 0.1).unwrap(), 2.0 * (-0.5f64).exp());
    match baseline_error_sq_bound(5.0, 100, 0) {
        Err(NystromError::Undetermined(reason)) => assert!(reason.contains("k_zero"), "{reason}"),
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn evaluate_paths_are_honest() {
    let reading = evaluate_nystrom(
        &serde_json::from_value(
            json!({"n": 100, "k": 10, "tail_sq": 5.0, "leverage_sq_sum": 2.0,
                   "rff_dim": 100, "rff_epsilon": 0.1}),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.baseline_sq_bound, 55.0);
    assert_eq!(reading.error_sq_bound, 75.0);
    assert_eq!(reading.leverage_term, Some(20.0));
    assert_eq!(
        reading.rff_failure_probability,
        Some(2.0 * (-0.5f64).exp())
    );

    match evaluate_nystrom(
        &serde_json::from_value(json!({"n": 10, "k": 20, "tail_sq": 5.0})).unwrap(),
    ) {
        Err(NystromError::Undetermined(reason)) => {
            assert!(reason.contains("k_exceeds_n"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_nystrom(
        &serde_json::from_value(
            json!({"n": 100, "k": 10, "tail_sq": 5.0, "leverage_sq_sum": 2.0,
                   "rff_dim": 100, "rff_epsilon": 0.1}),
        )
        .unwrap(),
    )
    .unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["baseline_sq_bound"].as_str(), Some("nystrom_baseline_bound"));
    assert_eq!(bindings["error_sq_bound"].as_str(), Some("nystrom_leverage_bound"));
    assert_eq!(bindings["leverage_term"].as_str(), Some("nystrom_leverage_term"));
    assert_eq!(bindings["rff_failure_probability"].as_str(), Some("nystrom_rff_failure"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    for id in ["nystrom_baseline_bound", "nystrom_leverage_bound", "nystrom_leverage_term", "nystrom_rff_failure"] {
        assert!(lib.get(id).is_some(), "绑定的公式 {id} 必须可解析");
    }
    let formula_baseline = match lib.eval("nystrom_baseline_bound", &[Value::Scalar(5.0), Value::Scalar(100.0), Value::Scalar(10.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("nystrom_baseline_bound 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.baseline_sq_bound, formula_baseline, "生产值必须来自公式求值器");
}

#[test]
fn missing_reference_reports_none_term_not_fabricated_correction() {
    let reading = evaluate_nystrom(
        &serde_json::from_value(json!({"n": 100, "k": 10, "tail_sq": 5.0})).unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "ready");
    assert_eq!(reading.leverage_term, None, "缺杠杆参照 ⇒ 修正项如实 None，不补造数值");
    assert_eq!(reading.baseline_sq_bound, 55.0);
    // 缺杠杆 ⇒ 全界退化为基线界（公式 nystrom_leverage_bound 在 leverage=0 时即基线），leverage_term=None 如实标注。
    assert_eq!(reading.error_sq_bound, 55.0);
    assert_eq!(reading.rff_failure_probability, None, "缺 RFF 参照 ⇒ None");
}
