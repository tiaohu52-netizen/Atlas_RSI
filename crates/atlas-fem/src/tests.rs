//! K31 接入测试：闭式参照全部手算（Céa、插值阶、刚度条件数），独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::fem::*;

#[test]
fn fem_laws_match_hand_values() {
    // h=0.1, k=1 ⇒ h^2 = 0.01；h^(−2) = 100。
    assert!((interpolation_order(0.1, 1).unwrap() - 0.01).abs() < 1e-15);
    assert!((stiffness_condition(0.1).unwrap() - 100.0).abs() < 1e-12);
    assert_eq!(cea_bound(2.0, 0.01).unwrap(), 0.02);
    match interpolation_order(0.0, 1) {
        Err(FemError::Undetermined(reason)) => assert!(reason.contains("h_invalid"), "{reason}"),
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn evaluate_paths_are_honest() {
    let reading = evaluate_fem(
        &serde_json::from_value(
            json!({"h": 0.1, "k": 1, "cea_constant": 2.0, "best_approximation": 0.01}),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert!((reading.interpolation_order - 0.01).abs() < 1e-15);
    assert!((reading.stiffness_condition - 100.0).abs() < 1e-12);
    assert_eq!(reading.cea_bound, Some(0.02));
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_fem(
        &serde_json::from_value(
            json!({"h": 0.1, "k": 1, "cea_constant": 2.0, "best_approximation": 0.01}),
        )
        .unwrap(),
    )
    .unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["interpolation_order"].as_str(), Some("fem_interpolation_order"));
    assert_eq!(bindings["stiffness_condition"].as_str(), Some("fem_stiffness_condition"));
    assert_eq!(bindings["cea_bound"].as_str(), Some("fem_cea"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    for name in ["fem_interpolation_order", "fem_stiffness_condition", "fem_cea"] {
        assert!(lib.get(name).is_some(), "绑定的公式必须可解析: {name}");
    }
    let formula_interp = match lib
        .eval("fem_interpolation_order", &[Value::Scalar(0.1), Value::Scalar(1.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("fem_interpolation_order 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.interpolation_order, formula_interp, "生产值必须来自公式求值器");
    let formula_cea = match lib
        .eval("fem_cea", &[Value::Scalar(2.0), Value::Scalar(0.01)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("fem_cea 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.cea_bound, Some(formula_cea));
}

#[test]
fn fem_laws_match_independent_oracle_across_meshes() {
    // 手算闭式真值：h^{k+1} 与 h^{-2}，不取自被测实现。
    for (h, k, interp) in [(0.5, 0u32, 0.5f64), (0.5, 2, 0.125), (0.25, 1, 0.0625)] {
        let reading = evaluate_fem(&serde_json::from_value(json!({"h": h, "k": k})).unwrap())
            .unwrap();
        assert_eq!(reading.status, "ready");
        assert!((reading.interpolation_order - interp).abs() < 1e-12, "h={h} k={k}");
        assert!(
            (reading.stiffness_condition - 1.0 / (h * h)).abs() < 1e-9,
            "h={h}"
        );
        assert!(reading.cea_bound.is_none());
    }
    // Céa：C·best = 3 × 0.02 = 0.06。
    assert_eq!(cea_bound(3.0, 0.02).unwrap(), 0.06);
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for bad_h in [0.0, -0.1] {
        let err = evaluate_fem(&serde_json::from_value(json!({"h": bad_h, "k": 1})).unwrap())
            .unwrap_err();
        assert!(matches!(err, FemError::Undetermined(_)), "h={bad_h} 应 undetermined，得 {err:?}");
    }
    // NaN/Inf 无法经 JSON 抵达（serde_json 映成 null）；直接调纯函数验有限性守卫。
    assert!(matches!(interpolation_order(f64::NAN, 1), Err(FemError::Undetermined(_))));
    assert!(matches!(stiffness_condition(f64::INFINITY), Err(FemError::Undetermined(_))));
    assert!(matches!(cea_bound(0.0, 0.01), Err(FemError::Undetermined(_))));
    assert!(matches!(cea_bound(2.0, -0.01), Err(FemError::Undetermined(_))));
    assert!(matches!(cea_bound(f64::NAN, 0.01), Err(FemError::Undetermined(_))));
}
