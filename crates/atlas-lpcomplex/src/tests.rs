//! K16 接入测试：闭式参照全部手算（Klee–Minty、内点法、对偶间隙），独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::lpcomplex::*;

fn approx(actual: f64, expected: f64, tol: f64) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "expected {expected}, got {actual} (tol {tol}, scale {scale})"
    );
}

#[test]
fn complexity_and_gap_match_hand_values() {
    approx(klee_minty_worst_case(3).unwrap(), 8.0, 1e-12);
    approx(interior_point_complexity(16, 1.0).unwrap(), 4.0, 1e-12);
    approx(duality_gap(10.0, 9.5).unwrap(), 0.5, 1e-12);
}

#[test]
fn evaluate_paths_are_honest() {
    let reading = evaluate_lpcomplex(
        &serde_json::from_value(json!({"n": 16, "l_bits": 2.0})).unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    approx(reading.klee_minty_worst_case, 65536.0, 1e-12);
    approx(reading.interior_point_complexity, 8.0, 1e-12);

    // 声明条件数超过 1/u ⇒ undetermined。
    let reading = evaluate_lpcomplex(
        &serde_json::from_value(
            json!({"n": 16, "renegar_condition": 1e20, "unit_roundoff": 1e-16}),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "undetermined", "{reading:#?}");
    assert_eq!(reading.ill_conditioned, Some(true));

    // 对偶间隙。
    let reading = evaluate_lpcomplex(
        &serde_json::from_value(
            json!({"n": 4, "primal_objective": 10.0, "dual_objective": 9.5}),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(reading.duality_gap, Some(0.5));

    // n = 0 ⇒ undetermined。
    match evaluate_lpcomplex(&serde_json::from_value(json!({"n": 0})).unwrap()) {
        Err(LpComplexError::Undetermined(reason)) => {
            assert!(reason.contains("n_zero"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_lpcomplex(
        &serde_json::from_value(
            json!({"n": 16, "l_bits": 2.0, "primal_objective": 10.0, "dual_objective": 9.5}),
        )
        .unwrap(),
    )
    .unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["klee_minty_worst_case"].as_str(), Some("lp_klee_minty"));
    assert_eq!(bindings["interior_point_complexity"].as_str(), Some("lp_interior_point"));
    assert_eq!(bindings["duality_gap"].as_str(), Some("lp_duality_gap"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    for name in ["lp_klee_minty", "lp_interior_point", "lp_duality_gap"] {
        assert!(lib.get(name).is_some(), "绑定的公式必须可解析: {name}");
    }
    let formula_km = match lib.eval("lp_klee_minty", &[Value::Scalar(16.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("lp_klee_minty 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.klee_minty_worst_case, formula_km, "生产值必须来自公式求值器");
    let formula_gap = match lib
        .eval("lp_duality_gap", &[Value::Scalar(10.0), Value::Scalar(9.5)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("lp_duality_gap 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.duality_gap, Some(formula_gap));
}

#[test]
fn lp_laws_match_independent_oracle_across_sizes() {
    // 手算闭式真值：2^n、√n·L、p−d，不取自被测实现。
    for (n, km) in [(1u32, 2.0f64), (4, 16.0), (10, 1024.0)] {
        approx(klee_minty_worst_case(n).unwrap(), km, 1e-9);
    }
    approx(interior_point_complexity(9, 3.0).unwrap(), 9.0, 1e-12);
    approx(interior_point_complexity(100, 0.5).unwrap(), 5.0, 1e-12);
    assert_eq!(duality_gap(7.0, 7.0).unwrap(), 0.0);
    assert_eq!(duality_gap(-2.0, 3.0).unwrap(), -5.0);
    let reading = evaluate_lpcomplex(
        &serde_json::from_value(json!({"n": 4, "l_bits": 3.0})).unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "ready");
    approx(reading.klee_minty_worst_case, 16.0, 1e-9);
    approx(reading.interior_point_complexity, 6.0, 1e-12);
    assert!(reading.duality_gap.is_none());
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    // L < 0 / 非有限 ⇒ undetermined。
    assert!(matches!(interior_point_complexity(16, -1.0), Err(LpComplexError::Undetermined(_))));
    assert!(matches!(interior_point_complexity(16, f64::NAN), Err(LpComplexError::Undetermined(_))));
    assert!(matches!(interior_point_complexity(16, f64::INFINITY), Err(LpComplexError::Undetermined(_))));
    // NaN/Inf 无法经 JSON 抵达（serde_json 映成 null）；直接调纯函数验有限性守卫。
    assert!(matches!(duality_gap(f64::NAN, 1.0), Err(LpComplexError::Undetermined(_))));
    assert!(matches!(duality_gap(1.0, f64::INFINITY), Err(LpComplexError::Undetermined(_))));
    // 2^n 上溢 ⇒ 公式求值失败 ⇒ undetermined，不兜底。
    assert!(matches!(klee_minty_worst_case(2000), Err(LpComplexError::Undetermined(_))));
    // n = 0 ⇒ undetermined（请求层守卫）。
    let err = evaluate_lpcomplex(&serde_json::from_value(json!({"n": 0})).unwrap()).unwrap_err();
    assert!(matches!(err, LpComplexError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
}
