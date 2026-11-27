//! K18 接入测试：闭式参照全部手算（Carson–Higham 收敛条件、标准不动点分析），
//! 独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::mixprec::*;

fn request(body: serde_json::Value) -> MixprecRequest {
    serde_json::from_value(body).expect("deserialize request")
}

#[test]
fn convergence_factor_and_fixed_point_match_hand_values() {
    // κ=1e3, u_lu=1e-4 ⇒ ρ = 0.1。
    assert!((convergence_factor(1e3, 1e-4).unwrap() - 0.1).abs() < 1e-15);
    // e* = κ·u_r/(1−ρ) = 1e3·1e-8/0.9 = 1.1111111111111112e-5。
    let fixed = fixed_point_error(1e3, 1e-4, 1e-8).unwrap();
    assert!((fixed - 1.1111111111111112e-5).abs() < 1e-20, "{fixed}");
    // ρ ≥ 1 ⇒ 不动点不存在。
    match fixed_point_error(1e4, 1e-4, 1e-8) {
        Err(MixprecError::Undetermined(reason)) => {
            assert!(reason.contains("no_convergence"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn single_precision_lu_double_residual_converges() {
    // 「单精度分解 + 双精度残差」：u_lu = 2⁻²⁴、u_r = 2⁻⁵³、κ = 1e4。
    let u_lu = 2.0f64.powi(-24);
    let u_r = 2.0f64.powi(-53);
    let reading = evaluate_mixprec(&request(json!({
        "kappa": 1e4, "u_lu": u_lu, "u_r": u_r,
        "e0": 1.0, "tolerance": 1e-9
    })))
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert!(reading.converges);
    assert!((reading.convergence_factor - 5.9604644775390625e-4).abs() < 1e-18);
    assert!((reading.fixed_point - 1.1108851637808908e-12).abs() < 1e-25);
    // 达到 1e-9 需要 2.791089772111073 次迭代。
    let iters = reading.iterations_to_tolerance.unwrap();
    assert!((iters - 2.791089772111073).abs() < 1e-12, "{iters}");
}

#[test]
fn required_and_selected_precision_are_the_coarsest_acceptable() {
    // 目标 ρ = 0.5 ⇒ u_lu ≤ 0.5/κ = 5e-5。
    assert!((required_lu_precision(1e4, 0.5).unwrap() - 5e-5).abs() < 1e-18);
    // 可用集里同时满足 ρ < 0.5 与 e* ≤ 1e-9 的最粗者是 2⁻²⁴。
    let selected = select_lu_precision(
        1e4,
        &[2.0f64.powi(-8), 2.0f64.powi(-11), 2.0f64.powi(-24), 2.0f64.powi(-53)],
        2.0f64.powi(-53),
        0.5,
        1e-9,
    )
    .unwrap();
    assert!((selected - 2.0f64.powi(-24)).abs() < 1e-20, "{selected}");

    // 请求路径：带 available_precisions + tolerance + target_rho。
    let reading = evaluate_mixprec(&request(json!({
        "kappa": 1e4, "u_lu": 2.0f64.powi(-24), "u_r": 2.0f64.powi(-53),
        "available_precisions": [2.0f64.powi(-8), 2.0f64.powi(-11), 2.0f64.powi(-24), 2.0f64.powi(-53)],
        "target_rho": 0.5, "tolerance": 1e-9
    })))
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert!(
        (reading.selected_precision.unwrap() - 2.0f64.powi(-24)).abs() < 1e-20,
        "{reading:#?}"
    );
}

#[test]
fn honest_boundaries() {
    // κ·u_lu ≥ 1 ⇒ 不收敛。
    match evaluate_mixprec(&request(json!({"kappa": 1e4, "u_lu": 1e-4, "u_r": 1e-8}))) {
        Err(MixprecError::Undetermined(reason)) => {
            assert!(reason.contains("no_convergence"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // κ ≤ 0 ⇒ 参数非法。
    match evaluate_mixprec(&request(json!({"kappa": 0.0, "u_lu": 1e-4, "u_r": 1e-8}))) {
        Err(MixprecError::Undetermined(reason)) => {
            assert!(reason.contains("parameter_invalid"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // u_lu ≤ 0 ⇒ 参数非法。
    match evaluate_mixprec(&request(json!({"kappa": 1e3, "u_lu": 0.0, "u_r": 1e-8}))) {
        Err(MixprecError::Undetermined(reason)) => {
            assert!(reason.contains("parameter_invalid"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // tol ≤ e* ⇒ 迭代次数不可定义。
    match evaluate_mixprec(&request(json!({
        "kappa": 1e3, "u_lu": 1e-4, "u_r": 1e-8, "e0": 1.0, "tolerance": 1e-9
    }))) {
        Err(MixprecError::Undetermined(reason)) => {
            assert!(reason.contains("iteration_count_undefined"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 可用精度集为空 ⇒ 无可选。
    match select_lu_precision(1e3, &[], 1e-8, 0.5, 1e-3) {
        Err(MixprecError::Undetermined(reason)) => {
            assert!(reason.contains("no_precision_qualifies"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 可用精度集全不满足 ⇒ 无可选。
    match select_lu_precision(1e12, &[1e-4, 1e-8], 1e-8, 0.5, 1e-3) {
        Err(MixprecError::Undetermined(reason)) => {
            assert!(reason.contains("no_precision_qualifies"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 缺 tolerance 却要求选精度 ⇒ missing。
    match evaluate_mixprec(&request(json!({
        "kappa": 1e4, "u_lu": 2.0f64.powi(-24), "u_r": 2.0f64.powi(-53),
        "available_precisions": [2.0f64.powi(-24)]
    }))) {
        Err(MixprecError::Missing(reason)) => assert!(reason.contains("tolerance"), "{reason}"),
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
}

#[test]
fn formula_rows_agree_with_the_rust_evaluator() {
    let lib = library();
    let scalar = |name: &str, args: &[Value]| -> f64 {
        match lib.eval(name, args).unwrap().unwrap() {
            Value::Scalar(value) => value,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    // ρ = κ·u_lu。
    let rho = scalar(
        "mixprec_convergence_factor",
        &[Value::Scalar(1e3), Value::Scalar(1e-4)],
    );
    assert!((rho - 0.1).abs() < 1e-15, "{rho}");
    // e* = κ·u_r/(1−κ·u_lu)。
    let fixed = scalar(
        "mixprec_fixed_point",
        &[Value::Scalar(1e3), Value::Scalar(1e-4), Value::Scalar(1e-8)],
    );
    assert!((fixed - 1.1111111111111112e-5).abs() < 1e-20, "{fixed}");
    // u_lu ≤ target/κ。
    let required = scalar(
        "mixprec_required_precision",
        &[Value::Scalar(1e4), Value::Scalar(0.5)],
    );
    assert!((required - 5e-5).abs() < 1e-18, "{required}");
    // 迭代次数 ln((tol−e*)/(e0−e*))/ln(ρ)。
    let iters = scalar(
        "mixprec_iteration_count",
        &[
            Value::Scalar(0.5),
            Value::Scalar(0.02),
            Value::Scalar(1.0),
            Value::Scalar(0.1),
        ],
    );
    assert!((iters - 3.6147098441152083).abs() < 1e-12, "{iters}");
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_mixprec(&request(json!({
        "kappa": 1e3, "u_lu": 1e-4, "u_r": 1e-8, "e0": 1.0, "tolerance": 1e-3
    })))
    .unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(
        bindings["convergence_factor"].as_str(),
        Some("mixprec_convergence_factor")
    );
    assert_eq!(bindings["fixed_point"].as_str(), Some("mixprec_fixed_point"));
    assert_eq!(
        bindings["iterations_to_tolerance"].as_str(),
        Some("mixprec_iteration_count")
    );
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    for name in [
        "mixprec_convergence_factor",
        "mixprec_fixed_point",
        "mixprec_iteration_count",
    ] {
        assert!(lib.get(name).is_some(), "绑定的公式 {name} 必须可解析");
    }
    let scalar = |name: &str, args: &[Value]| -> f64 {
        match lib.eval(name, args).unwrap().unwrap() {
            Value::Scalar(value) => value,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    assert_eq!(
        reading.convergence_factor,
        scalar(
            "mixprec_convergence_factor",
            &[Value::Scalar(1e3), Value::Scalar(1e-4)]
        ),
        "生产值必须来自公式求值器"
    );
    assert_eq!(
        reading.fixed_point,
        scalar(
            "mixprec_fixed_point",
            &[Value::Scalar(1e3), Value::Scalar(1e-4), Value::Scalar(1e-8)]
        ),
        "生产值必须来自公式求值器"
    );
    assert_eq!(
        reading.iterations_to_tolerance,
        Some(scalar(
            "mixprec_iteration_count",
            &[
                Value::Scalar(reading.convergence_factor),
                Value::Scalar(reading.fixed_point),
                Value::Scalar(1.0),
                Value::Scalar(1e-3)
            ]
        )),
        "生产值必须来自公式求值器"
    );
}

#[test]
fn mixprec_matches_independent_oracle_across_parameters() {
    // 手算 ρ = κ·u_lu 与 e* = κ·u_r/(1−ρ)，不取自被测实现。
    for (kappa, u_lu, u_r, rho, e_star) in [
        (1e3f64, 1e-4f64, 1e-8f64, 0.1f64, 1.1111111111111112e-5f64),
        (1e2, 1e-3, 1e-6, 0.1, 1.1111111111111112e-4),
        (10.0, 0.05, 0.001, 0.5, 0.02),
        (4.0, 0.125, 0.01, 0.5, 0.08),
    ] {
        let got_rho = convergence_factor(kappa, u_lu).unwrap();
        assert!((got_rho - rho).abs() <= 1e-12 * rho, "κ={kappa}");
        let got_e = fixed_point_error(kappa, u_lu, u_r).unwrap();
        assert!((got_e - e_star).abs() <= 1e-12 * e_star, "κ={kappa}");
        let reading = evaluate_mixprec(&request(json!({
            "kappa": kappa, "u_lu": u_lu, "u_r": u_r
        })))
        .unwrap();
        assert_eq!(reading.status, "ready", "{reading:#?}");
        assert!(reading.converges);
        assert!((reading.convergence_factor - rho).abs() <= 1e-12 * rho);
        assert!((reading.fixed_point - e_star).abs() <= 1e-12 * e_star);
    }
    // 手算迭代次数 ln((tol−e*)/(e0−e*))/ln(ρ)。
    for (kappa, u_lu, u_r, e0, tol, expect) in [
        (10.0f64, 0.05f64, 0.001f64, 1.0f64, 0.1f64, 3.6147098441152083f64),
        (1e3, 1e-4, 1e-8, 1.0, 1e-3, 3.0048476772733608),
    ] {
        let got = iterations_to_tolerance(kappa, u_lu, u_r, e0, tol).unwrap();
        assert!((got - expect).abs() <= 1e-12 * expect, "{got}");
    }
    // 手算所需精度 target/κ。
    for (kappa, target, expect) in [
        (1e4f64, 0.5f64, 5e-5f64),
        (100.0, 0.25, 0.0025),
    ] {
        let got = required_lu_precision(kappa, target).unwrap();
        assert!((got - expect).abs() <= 1e-18, "{got}");
    }
}

#[test]
fn non_finite_and_out_of_domain_iterations_are_undetermined() {
    // 非有限输入不得被兜底成数（NaN 无法经 JSON 抵达，直接调纯函数）。
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            convergence_factor(bad, 1e-4),
            Err(MixprecError::Undetermined(_))
        ));
        assert!(matches!(
            convergence_factor(1e3, bad),
            Err(MixprecError::Undetermined(_))
        ));
        assert!(matches!(
            fixed_point_error(1e3, 1e-4, bad),
            Err(MixprecError::Undetermined(_))
        ));
        assert!(matches!(
            required_lu_precision(bad, 0.5),
            Err(MixprecError::Undetermined(_))
        ));
    }
    // e0 ≤ e* ⇒ 迭代次数无定义。
    let err = iterations_to_tolerance(10.0, 0.05, 0.001, 0.01, 0.1).unwrap_err();
    assert!(matches!(err, MixprecError::Undetermined(_)), "{err:?}");
    assert!(err.reason().contains("iteration_count_undefined"), "{err:?}");
    // ρ ≥ 1 ⇒ 迭代次数无定义。
    let err = iterations_to_tolerance(1e4, 1e-4, 1e-8, 1.0, 1e-3).unwrap_err();
    assert!(err.reason().contains("iteration_count_undefined"), "{err:?}");
    // 目标 ρ 不在 (0,1) ⇒ 所需精度无定义。
    for target in [0.0f64, 1.0, -0.5] {
        let err = required_lu_precision(1e4, target).unwrap_err();
        assert!(err.reason().contains("parameter_invalid"), "{err:?}");
    }
}
