//! K10 接入测试：闭式参照全部手算（Young 最优松弛、Hestenes–Stiefel 率），
//! 独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::iterconv::*;

fn request(body: serde_json::Value) -> IterConvRequest {
    serde_json::from_value(body).expect("deserialize request")
}

#[test]
fn stationary_rate_is_the_spectral_radius() {
    assert_eq!(stationary_rate(0.5).unwrap(), 0.5);
    assert_eq!(stationary_rate(1.5).unwrap(), 1.5);
}

#[test]
fn sor_optimal_omega_matches_hand_value() {
    // 2/(1+√(1−0.25)) = 2/(1+√0.75) = 1.0717967697244908。
    let omega = sor_optimal_omega(0.5).unwrap();
    assert!((omega - 1.0717967697244908).abs() < 1e-15, "{omega}");
    // |ρ(J)| ≥ 1 ⇒ 无定义。
    for rho in [1.0, -1.0, 1.5] {
        match sor_optimal_omega(rho) {
            Err(IterConvError::Undetermined(reason)) => {
                assert!(reason.contains("rho_jacobi_out_of_range"), "{reason}")
            }
            other => panic!("ρ={rho} 必须产出 Undetermined，得到 {other:?}"),
        }
    }
}

#[test]
fn cg_rate_and_error_bound_match_hand_values() {
    // (√100−1)/(√100+1) = 9/11。
    let rate = cg_rate(100.0).unwrap();
    assert!((rate - 9.0 / 11.0).abs() < 1e-15, "{rate}");
    // κ < 1 ⇒ 非法（非 SPD 或退化）。
    match cg_rate(0.5) {
        Err(IterConvError::Undetermined(reason)) => {
            assert!(reason.contains("kappa_invalid"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 2·(9/11)^10·1 = 0.26886126549862405。
    let bound = cg_error_bound(rate, 10, 1.0).unwrap();
    assert!((bound - 0.26886126549862405).abs() < 1e-15, "{bound}");
    // 2·(9/11)^5·1 = 0.7332956641064012。
    let bound = cg_error_bound(rate, 5, 1.0).unwrap();
    assert!((bound - 0.7332956641064012).abs() < 1e-15, "{bound}");
    // rate ∉ (0,1) ⇒ 无定义。
    match cg_error_bound(1.0, 5, 1.0) {
        Err(IterConvError::Undetermined(reason)) => {
            assert!(reason.contains("rate_invalid"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn evaluate_paths_are_honest() {
    // 定常迭代：ρ=0.5 ⇒ 收敛。
    let reading = evaluate_iterconv(&request(json!({
        "method": "jacobi", "spectral_radius": 0.5
    })))
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.rate, Some(0.5));
    assert_eq!(reading.converges, Some(true));

    // ρ=1.5 ⇒ 发散。
    let reading = evaluate_iterconv(&request(json!({
        "method": "gauss_seidel", "spectral_radius": 1.5
    })))
    .unwrap();
    assert_eq!(reading.converges, Some(false), "{reading:#?}");

    // SOR：给 ρ(J) 与谱半径。
    let reading = evaluate_iterconv(&request(json!({
        "method": "sor", "rho_jacobi": 0.5, "spectral_radius": 0.4
    })))
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert!((reading.sor_optimal_omega.unwrap() - 1.0717967697244908).abs() < 1e-15);
    assert_eq!(reading.rate, Some(0.4));
    assert_eq!(reading.converges, Some(true));

    // CG：κ 与误差界。
    let reading = evaluate_iterconv(&request(json!({
        "method": "cg", "kappa": 100.0, "iterations": 10, "e0": 1.0
    })))
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert!((reading.rate.unwrap() - 9.0 / 11.0).abs() < 1e-15);
    assert!((reading.error_bound.unwrap() - 0.26886126549862405).abs() < 1e-15);

    // GMRES：诚实不可算。
    let reading = evaluate_iterconv(&request(json!({
        "method": "gmres", "kappa": 100.0
    })))
    .unwrap();
    assert_eq!(reading.status, "undetermined", "{reading:#?}");
    assert!(reading.reason.unwrap().contains("gmres_needs_spectrum"));

    // 未知方法 ⇒ undetermined。
    match evaluate_iterconv(&request(json!({"method": "multigrid"}))) {
        Err(IterConvError::Undetermined(reason)) => {
            assert!(reason.contains("unknown_method"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 缺谱半径 ⇒ missing。
    match evaluate_iterconv(&request(json!({"method": "jacobi"}))) {
        Err(IterConvError::Missing(reason)) => assert!(reason.contains("spectral_radius"), "{reason}"),
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
    // SOR 缺 ρ(J) ⇒ missing。
    match evaluate_iterconv(&request(json!({"method": "sor", "spectral_radius": 0.4}))) {
        Err(IterConvError::Missing(reason)) => assert!(reason.contains("rho_jacobi"), "{reason}"),
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
    // CG 缺 κ ⇒ missing。
    match evaluate_iterconv(&request(json!({"method": "cg"}))) {
        Err(IterConvError::Missing(reason)) => assert!(reason.contains("kappa"), "{reason}"),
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
    let rate = scalar("iter_conv_stationary_rate", &[Value::Scalar(0.5)]);
    assert!((rate - 0.5).abs() < 1e-15, "{rate}");
    let omega = scalar("iter_conv_sor_optimal_omega", &[Value::Scalar(0.5)]);
    assert!((omega - 1.0717967697244908).abs() < 1e-15, "{omega}");
    let cg = scalar("iter_conv_cg_rate", &[Value::Scalar(100.0)]);
    assert!((cg - 9.0 / 11.0).abs() < 1e-15, "{cg}");
    let bound = scalar(
        "iter_conv_cg_error_bound",
        &[Value::Scalar(1.0), Value::Scalar(9.0 / 11.0), Value::Scalar(10.0)],
    );
    assert!((bound - 0.26886126549862405).abs() < 1e-15, "{bound}");
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let lib = library();
    let scalar = |name: &str, args: &[Value]| -> f64 {
        match lib.eval(name, args).unwrap().unwrap() {
            Value::Scalar(v) => v,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    for name in [
        "iter_conv_stationary_rate",
        "iter_conv_sor_optimal_omega",
        "iter_conv_cg_rate",
        "iter_conv_cg_error_bound",
    ] {
        assert!(lib.get(name).is_some(), "绑定的公式必须可解析: {name}");
    }

    // CG 路径：rate 与 error_bound 必须逐位来自求值器。
    let reading = evaluate_iterconv(&request(json!({
        "method": "cg", "kappa": 100.0, "iterations": 10, "e0": 1.0
    })))
    .unwrap();
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["rate_cg"].as_str(), Some("iter_conv_cg_rate"));
    assert_eq!(bindings["error_bound"].as_str(), Some("iter_conv_cg_error_bound"));
    let formula_rate = scalar("iter_conv_cg_rate", &[Value::Scalar(100.0)]);
    assert_eq!(reading.rate, Some(formula_rate), "生产值必须来自公式求值器");
    let formula_bound = scalar(
        "iter_conv_cg_error_bound",
        &[Value::Scalar(1.0), Value::Scalar(formula_rate), Value::Scalar(10.0)],
    );
    assert_eq!(reading.error_bound, Some(formula_bound), "生产值必须来自公式求值器");

    // SOR 路径：ω* 与定常 rate 都经求值器。
    let reading = evaluate_iterconv(&request(json!({
        "method": "sor", "rho_jacobi": 0.5, "spectral_radius": 0.4
    })))
    .unwrap();
    assert_eq!(bindings["sor_optimal_omega"].as_str(), Some("iter_conv_sor_optimal_omega"));
    assert_eq!(bindings["rate_stationary"].as_str(), Some("iter_conv_stationary_rate"));
    let formula_omega = scalar("iter_conv_sor_optimal_omega", &[Value::Scalar(0.5)]);
    assert_eq!(reading.sor_optimal_omega, Some(formula_omega), "生产值必须来自公式求值器");
    let formula_rate = scalar("iter_conv_stationary_rate", &[Value::Scalar(0.4)]);
    assert_eq!(reading.rate, Some(formula_rate), "生产值必须来自公式求值器");
}

#[test]
fn convergence_matches_independent_oracle_across_points() {
    // 独立手算闭式真值（Young / Hestenes–Stiefel 逐点代数化简），不取自被测实现。
    // SOR：ρ=0 ⇒ ω*=1；ρ=0.6 ⇒ 2/(1+0.8)=10/9；ρ=0.8 ⇒ 2/(1+0.6)=1.25。
    for (rho, oracle) in [(0.0f64, 1.0f64), (0.6, 10.0 / 9.0), (0.8, 1.25)] {
        let got = sor_optimal_omega(rho).unwrap();
        assert!(
            (got - oracle).abs() <= 1e-12 * oracle.abs().max(1.0),
            "ρ(J)={rho}: got {got}, 手算 oracle {oracle}"
        );
    }
    // CG：κ=1 ⇒ 0；κ=4 ⇒ 1/3；κ=9 ⇒ 1/2；κ=100 ⇒ 9/11。
    for (kappa, oracle) in [(1.0f64, 0.0f64), (4.0, 1.0 / 3.0), (9.0, 0.5), (100.0, 9.0 / 11.0)] {
        let got = cg_rate(kappa).unwrap();
        assert!(
            (got - oracle).abs() <= 1e-12 * oracle.abs().max(1.0),
            "κ={kappa}: got {got}, 手算 oracle {oracle}"
        );
    }
    // 误差界：2·rate^k·e0 逐点手算。
    for (rate, k, e0, oracle) in [
        (0.5f64, 0u32, 3.0f64, 6.0),                  // 2·1·3
        (0.5, 1, 1.0, 1.0),                          // 2·0.5·1
        (0.5, 3, 1.0, 0.25),                         // 2·(1/8)·1
        (9.0 / 11.0, 10, 1.0, 0.26886126549862405),   // 手算常数
    ] {
        let got = cg_error_bound(rate, k, e0).unwrap();
        assert!(
            (got - oracle).abs() <= 1e-12 * oracle.abs().max(1.0),
            "rate={rate} k={k} e0={e0}: got {got}, 手算 oracle {oracle}"
        );
    }
    // 定常迭代 rate = ρ 逐点。
    for rho in [0.0f64, 0.25, 0.5, 1.5] {
        assert_eq!(stationary_rate(rho).unwrap(), rho, "ρ={rho}");
    }
}

#[test]
fn non_finite_and_out_of_domain_facts_are_undetermined() {
    // NaN / Inf 无法经 JSON 抵达（serde_json 映成 null）；直接调纯函数验守卫。
    assert!(matches!(stationary_rate(f64::NAN), Err(IterConvError::Undetermined(_))));
    assert!(matches!(stationary_rate(f64::INFINITY), Err(IterConvError::Undetermined(_))));
    assert!(matches!(cg_error_bound(0.5, 3, 0.0), Err(IterConvError::Undetermined(_))));
    assert!(matches!(cg_error_bound(0.5, 3, f64::NAN), Err(IterConvError::Undetermined(_))));
    assert!(matches!(sor_optimal_omega(f64::NAN), Err(IterConvError::Undetermined(_))));
    assert!(matches!(cg_rate(f64::INFINITY), Err(IterConvError::Undetermined(_))));
    // 请求侧：谱半径 NaN ⇒ undetermined，不补 0。
    let bad = IterConvRequest {
        method: "jacobi".into(),
        spectral_radius: Some(f64::NAN),
        kappa: None,
        rho_jacobi: None,
        iterations: None,
        e0: None,
    };
    assert!(matches!(evaluate_iterconv(&bad), Err(IterConvError::Undetermined(_))));
}
