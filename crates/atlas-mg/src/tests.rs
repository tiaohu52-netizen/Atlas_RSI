//! K19 接入测试：闭式参照全部手算（两网格界、V/W-cycle 量级），独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::mg::*;

#[test]
fn two_grid_bound_matches_hand_value() {
    // 1 − 1/(2·10) = 0.95。
    assert!((two_grid_factor_bound(2.0, 10.0).unwrap() - 0.95).abs() < 1e-15);
    assert_eq!(v_cycle_order(8).unwrap(), 8.0);
    assert!((w_cycle_order(8).unwrap() - 8.0 * 8.0f64.ln()).abs() < 1e-15);
    match two_grid_factor_bound(0.5, 1.0) {
        Err(MgError::Undetermined(reason)) => {
            assert!(reason.contains("two_grid_vacuous"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn evaluate_paths_are_honest() {
    let reading = evaluate_mg(
        &serde_json::from_value(json!({"n": 8, "smoothing_constant": 2.0, "kappa": 10.0})).unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert!((reading.two_grid_factor_bound - 0.95).abs() < 1e-15);
    assert_eq!(reading.cycle, "v");
    assert_eq!(reading.v_cycle_order, 8.0);

    // μ ≥ 1 ⇒ undetermined。
    let reading = evaluate_mg(
        &serde_json::from_value(
            json!({"n": 8, "smoothing_constant": 2.0, "kappa": 10.0, "smoother_factor": 1.2}),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "undetermined", "{reading:#?}");
    assert_eq!(reading.smoothing, Some(false));
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_mg(
        &serde_json::from_value(json!({"n": 8, "smoothing_constant": 2.0, "kappa": 10.0})).unwrap(),
    )
    .unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["two_grid_factor_bound"].as_str(), Some("mg_two_grid_factor"));
    assert_eq!(bindings["v_cycle_order"].as_str(), Some("mg_v_cycle_order"));
    assert_eq!(bindings["w_cycle_order"].as_str(), Some("mg_w_cycle_order"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    for name in ["mg_two_grid_factor", "mg_v_cycle_order", "mg_w_cycle_order"] {
        assert!(lib.get(name).is_some(), "绑定的公式必须可解析: {name}");
    }
    let formula_factor = match lib
        .eval("mg_two_grid_factor", &[Value::Scalar(2.0), Value::Scalar(10.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("mg_two_grid_factor 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.two_grid_factor_bound, formula_factor, "生产值必须来自公式求值器");
    let formula_w = match lib.eval("mg_w_cycle_order", &[Value::Scalar(8.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("mg_w_cycle_order 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.w_cycle_order, formula_w);
}

#[test]
fn mg_laws_match_independent_oracle_across_parameters() {
    // 手算闭式真值：1 − 1/(C·κ)、n、n·ln n，不取自被测实现。
    for (c, kappa, factor) in [(2.0f64, 10.0f64, 0.95f64), (4.0, 2.0, 0.875), (1.5, 4.0, 1.0 - 1.0 / 6.0)] {
        let reading = evaluate_mg(
            &serde_json::from_value(json!({"n": 8, "smoothing_constant": c, "kappa": kappa})).unwrap(),
        )
        .unwrap();
        assert_eq!(reading.status, "ready");
        assert!((reading.two_grid_factor_bound - factor).abs() < 1e-15, "C={c} κ={kappa}");
    }
    assert_eq!(v_cycle_order(1).unwrap(), 1.0);
    assert_eq!(v_cycle_order(64).unwrap(), 64.0);
    assert_eq!(w_cycle_order(1).unwrap(), 0.0);
    assert!((w_cycle_order(16).unwrap() - 16.0 * 16.0f64.ln()).abs() < 1e-12);
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    // C·κ ≤ 1 ⇒ 界空泛。
    assert!(matches!(two_grid_factor_bound(0.5, 1.0), Err(MgError::Undetermined(_))));
    assert!(matches!(two_grid_factor_bound(1.0, 1.0), Err(MgError::Undetermined(_))));
    assert!(matches!(two_grid_factor_bound(0.0, 10.0), Err(MgError::Undetermined(_))));
    assert!(matches!(two_grid_factor_bound(2.0, 0.5), Err(MgError::Undetermined(_))));
    // n = 0 ⇒ 量级无定义（w_cycle 旧手写式在 n=0 会产 NaN，现在如实 undetermined）。
    assert!(matches!(v_cycle_order(0), Err(MgError::Undetermined(_))));
    assert!(matches!(w_cycle_order(0), Err(MgError::Undetermined(_))));
    // NaN/Inf 无法经 JSON 抵达；直接调纯函数验有限性守卫。
    assert!(matches!(two_grid_factor_bound(f64::NAN, 10.0), Err(MgError::Undetermined(_))));
    assert!(matches!(two_grid_factor_bound(2.0, f64::INFINITY), Err(MgError::Undetermined(_))));
    let err = evaluate_mg(
        &serde_json::from_value(json!({"n": 0, "smoothing_constant": 2.0, "kappa": 10.0})).unwrap(),
    )
    .unwrap_err();
    assert!(matches!(err, MgError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
}
