//! K36 接入测试：闭式参照全部手算（收敛阶、均方稳定因子），独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::sde::*;

#[test]
fn sde_laws_match_hand_values() {
    // 手算真值：Euler–Maruyama 强阶 1/2、弱阶 1，Milstein 强阶 1（独立于被测实现）。
    assert_eq!(em_strong_order().unwrap(), 0.5);
    assert_eq!(em_weak_order().unwrap(), 1.0);
    assert_eq!(milstein_strong_order().unwrap(), 1.0);
    // λ=-2, μ=0.1, dt=0.5 ⇒ (1−1)² + 0.01·0.5 = 0.005。
    assert!((mean_square_factor(-2.0, 0.1, 0.5).unwrap() - 0.005).abs() < 1e-15);
    match mean_square_factor(-2.0, 0.1, 0.0) {
        Err(SdeError::Undetermined(reason)) => assert!(reason.contains("dt_invalid"), "{reason}"),
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn evaluate_paths_are_honest() {
    let reading = evaluate_sde(
        &serde_json::from_value(json!({"lambda": -2.0, "mu": 0.1, "dt": 0.5})).unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert!((reading.mean_square_factor.unwrap() - 0.005).abs() < 1e-15);
    assert_eq!(reading.mean_square_stable, Some(true));

    let reading = evaluate_sde(
        &serde_json::from_value(json!({"lambda": 0.0, "mu": 1.0, "dt": 0.5})).unwrap(),
    )
    .unwrap();
    assert_eq!(reading.mean_square_stable, Some(false), "{reading:#?}");

    let reading = evaluate_sde(
        &serde_json::from_value(json!({"request_talay_tubaro": true})).unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "undetermined", "{reading:#?}");
}

fn request(lambda: f64, mu: f64, dt: f64) -> SdeRequest {
    serde_json::from_value(json!({"lambda": lambda, "mu": mu, "dt": dt})).unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_sde(&request(-2.0, 0.1, 0.5)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["mean_square_factor"].as_str(), Some("sde_em_ms_factor"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("sde_em_ms_factor").is_some(), "绑定的公式必须可解析");
    let formula = match lib
        .eval("sde_em_ms_factor", &[Value::Scalar(-2.0), Value::Scalar(0.1), Value::Scalar(0.5)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("sde_em_ms_factor 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.mean_square_factor, Some(formula), "生产值必须来自公式求值器");
}

#[test]
fn mean_square_factor_matches_independent_oracle() {
    // 独立手算闭式真值 (1+λΔt)² + μ²Δt，不取自被测实现。
    for (lambda, mu, dt) in [
        (-2.0, 0.1, 0.5),
        (0.0, 1.0, 0.5),
        (-1.0, 0.0, 0.25),
        (1.0, 2.0, 0.1),
    ] {
        let oracle = (1.0 + lambda * dt) * (1.0 + lambda * dt) + mu * mu * dt;
        let got = mean_square_factor(lambda, mu, dt).unwrap();
        assert!((got - oracle).abs() < 1e-12, "λ={lambda}, μ={mu}, Δt={dt}: {got} vs {oracle}");
        let reading = evaluate_sde(&request(lambda, mu, dt)).unwrap();
        assert_eq!(reading.mean_square_factor, Some(got));
        assert_eq!(reading.mean_square_stable, Some(oracle < 1.0));
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for bad_dt in [0.0, -0.5] {
        let err = mean_square_factor(-2.0, 0.1, bad_dt).unwrap_err();
        assert!(matches!(err, SdeError::Undetermined(_)), "Δt={bad_dt} 应 undetermined，得 {err:?}");
    }
    // NaN/Inf 无法经 JSON 抵达；直接调函数验有限性守卫。
    assert!(matches!(mean_square_factor(f64::NAN, 0.1, 0.5), Err(SdeError::Undetermined(_))));
    assert!(matches!(mean_square_factor(-2.0, f64::INFINITY, 0.5), Err(SdeError::Undetermined(_))));
    // 缺系数/步长 ⇒ 不产出均方读数（Option=None），不补 0、不猜。
    let reading = evaluate_sde(&serde_json::from_value(json!({})).unwrap()).unwrap();
    assert_eq!(reading.mean_square_factor, None);
    assert_eq!(reading.mean_square_stable, None);
    assert_eq!(reading.status, "ready");
}

/// 收敛阶读数必须来自公式库，而不是 crate 里的同值常量（常量回显 = 第二份数学定义）。
#[test]
fn order_readings_come_from_the_formula_library_not_declared_constants() {
    let lib = library();
    let reading = evaluate_sde(&serde_json::from_value(json!({})).unwrap()).unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    for (field, formula, value) in [
        ("em_strong_order", "sde_em_strong_order", reading.em_strong_order),
        ("em_weak_order", "sde_em_weak_order", reading.em_weak_order),
        ("milstein_strong_order", "sde_milstein_strong_order", reading.milstein_strong_order),
    ] {
        assert_eq!(
            reading.provenance["formula_bindings"][field].as_str(),
            Some(formula),
            "读数必须绑定公式 {formula}"
        );
        let formula_value = match lib.eval(formula, &[]).unwrap().unwrap() {
            Value::Scalar(v) => v,
            other => panic!("{formula} 应返回标量，得到 {other:?}"),
        };
        assert_eq!(value, formula_value, "读数 {field} 必须逐位来自公式求值器");
    }
    // 影子常量：同值 `pub const` 若回来，读数可以绕开公式库，本测试必须红。
    let source = include_str!("sde.rs");
    for banned in [
        "pub const EM_STRONG_ORDER",
        "pub const EM_WEAK_ORDER",
        "pub const MILSTEIN_STRONG_ORDER",
    ] {
        assert!(!source.contains(banned), "不得保留同值常量影子：{banned}");
    }
    for formula in [
        "sde_em_strong_order",
        "sde_em_weak_order",
        "sde_milstein_strong_order",
    ] {
        let call = format!("eval_scalar({:?}, &[])", formula);
        assert!(source.contains(&call), "生产路径必须按名求值：{call}");
    }
    // 字段初始化必须直接把求值结果写进读数；换成字面量就绕开了公式库。
    for field in ["em_strong_order", "em_weak_order", "milstein_strong_order"] {
        let init = format!("{0}: {0}()?,", field);
        assert!(source.contains(&init), "字段初始化必须来自求值器：{init}");
    }
}
