//! K24 接入测试：闭式参照全部手算（Dahlquist 障碍、刚性比、步长上限、Horner 求值）。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::odestab::*;

#[test]
fn stiffness_and_step_limit_match_hand_values() {
    assert_eq!(stiffness_ratio(100.0, 1.0).unwrap(), 100.0);
    assert_eq!(explicit_step_limit(2.0, 10.0).unwrap(), 0.2);
    assert_eq!(DAHLQUIST_BARRIER, 2);
    match stiffness_ratio(1.0, 0.0) {
        Err(OdeStabError::Undetermined(reason)) => {
            assert!(reason.contains("stiffness_degenerate"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn stability_magnitude_matches_hand_value() {
    // R(z) = 1 + z ⇒ |R(−1+0i)| = 0。
    assert!(stability_magnitude(&[1.0, 1.0], -1.0, 0.0).unwrap().abs() < 1e-15);
    // R(z) = 1 + z ⇒ |R(−3+4i)| = |−2+4i| = sqrt(20)。
    let m = stability_magnitude(&[1.0, 1.0], -3.0, 4.0).unwrap();
    assert!((m - 20.0f64.sqrt()).abs() < 1e-15, "{m}");
}

#[test]
fn evaluate_paths_are_honest() {
    let reading = evaluate_odestab(
        &serde_json::from_value(
            json!({"stability_coeffs": [1.0, 1.0], "z_real": -1.0, "z_imag": 0.0,
                   "lambda_fast": 100.0, "lambda_slow": 1.0, "step_constant": 2.0}),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert!(reading.stability_magnitude.unwrap().abs() < 1e-15);
    assert_eq!(reading.a_stable_at_point, Some(true));
    assert_eq!(reading.stiffness_ratio, Some(100.0));
    assert_eq!(reading.step_limit, Some(0.02));

    // 阶条件请求但表/容差不齐 ⇒ undetermined 并逐项点名缺什么（不再一揽子
    // "未登记"——1–4 阶 8 棵树已由本 crate 单一实现逐树判定）。
    let reading = evaluate_odestab(
        &serde_json::from_value(json!({"request_order_conditions": true})).unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "undetermined", "{reading:#?}");
    assert!(reading.reason.unwrap().contains("order_conditions_inputs_missing"));
    assert!(reading.butcher_order_conditions.is_none());

    // |R| > 1 且 Re z < 0 ⇒ undetermined。
    let reading = evaluate_odestab(
        &serde_json::from_value(
            json!({"stability_coeffs": [1.0, 1.0], "z_real": -3.0, "z_imag": 4.0}),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "undetermined", "{reading:#?}");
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
    assert_eq!(scalar("ode_dahlquist_barrier", &[]), 2.0);
    assert_eq!(
        scalar("ode_stiffness_ratio", &[Value::Scalar(100.0), Value::Scalar(1.0)]),
        100.0
    );
    assert_eq!(
        scalar("ode_explicit_step_limit", &[Value::Scalar(2.0), Value::Scalar(10.0)]),
        0.2
    );
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_odestab(
        &serde_json::from_value(
            json!({"lambda_fast": 100.0, "lambda_slow": 4.0, "step_constant": 2.0}),
        )
        .unwrap(),
    )
    .unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["stiffness_ratio"].as_str(), Some("ode_stiffness_ratio"));
    assert_eq!(bindings["step_limit"].as_str(), Some("ode_explicit_step_limit"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    for name in ["ode_stiffness_ratio", "ode_explicit_step_limit"] {
        assert!(lib.get(name).is_some(), "绑定的公式 {name} 必须可解析");
    }
    let scalar = |name: &str, args: &[Value]| -> f64 {
        match lib.eval(name, args).unwrap().unwrap() {
            Value::Scalar(value) => value,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    assert_eq!(
        reading.stiffness_ratio,
        Some(scalar(
            "ode_stiffness_ratio",
            &[Value::Scalar(100.0), Value::Scalar(4.0)]
        )),
        "生产值必须来自公式求值器"
    );
    assert_eq!(
        reading.step_limit,
        Some(scalar(
            "ode_explicit_step_limit",
            &[Value::Scalar(2.0), Value::Scalar(100.0)]
        )),
        "生产值必须来自公式求值器"
    );
    // Dahlquist 障碍是发表定理常量，不是算出来的量。
    assert_eq!(reading.dahlquist_barrier, DAHLQUIST_BARRIER);
}

#[test]
fn stiffness_and_step_limit_match_independent_oracle() {
    // 手算 |λ_fast|/|λ_slow|，不取自被测实现。
    for (fast, slow, expect) in [
        (100.0f64, 1.0f64, 100.0f64),
        (-100.0, 1.0, 100.0),
        (1.0, -4.0, 0.25),
        (0.5, 0.001, 500.0),
        (2.0, 8.0, 0.25),
    ] {
        assert_eq!(stiffness_ratio(fast, slow).unwrap(), expect);
        let reading = evaluate_odestab(
            &serde_json::from_value(
                json!({"lambda_fast": fast, "lambda_slow": slow}),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(reading.stiffness_ratio, Some(expect));
    }
    // 手算 c/|λ_max|。
    for (c, lambda, expect) in [
        (2.0f64, 10.0f64, 0.2f64),
        (2.0, 100.0, 0.02),
        (1.0, 4.0, 0.25),
        (0.5, 2.0, 0.25),
    ] {
        assert_eq!(explicit_step_limit(c, lambda).unwrap(), expect);
        let reading = evaluate_odestab(
            &serde_json::from_value(
                json!({"step_constant": c, "lambda_fast": lambda}),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(reading.step_limit, Some(expect));
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    // |λ_slow| = 0 ⇒ 刚性比无定义。
    let err = stiffness_ratio(1.0, 0.0).unwrap_err();
    assert!(matches!(err, OdeStabError::Undetermined(_)), "{err:?}");
    assert!(err.reason().contains("stiffness_degenerate"), "{err:?}");
    // 非正步长常数 / 非正 λ_max。
    for (c, lambda) in [(0.0f64, 10.0f64), (-2.0, 10.0), (2.0, 0.0), (2.0, -1.0)] {
        let err = explicit_step_limit(c, lambda).unwrap_err();
        assert!(matches!(err, OdeStabError::Undetermined(_)), "{err:?}");
    }
    // 非有限输入不得被兜底成数。
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            stiffness_ratio(bad, 1.0),
            Err(OdeStabError::Undetermined(_))
        ));
        assert!(matches!(
            stiffness_ratio(1.0, bad),
            Err(OdeStabError::Undetermined(_))
        ));
        assert!(matches!(
            explicit_step_limit(bad, 10.0),
            Err(OdeStabError::Undetermined(_))
        ));
        assert!(matches!(
            explicit_step_limit(2.0, bad),
            Err(OdeStabError::Undetermined(_))
        ));
    }
    // 空系数 ⇒ Horner 无定义（留在 Rust 的那条路径同样如实）。
    assert!(matches!(
        stability_magnitude(&[], -1.0, 0.0),
        Err(OdeStabError::Undetermined(_))
    ));
    // 缺特征值声明 ⇒ 不猜刚性比。
    let reading = evaluate_odestab(&serde_json::from_value(json!({})).unwrap()).unwrap();
    assert_eq!(reading.stiffness_ratio, None);
    assert_eq!(reading.step_limit, None);
}

// —— Butcher 阶条件（R19/R20：1–4 阶 8 棵 rooted tree 的 crate 单一实现）——

fn order_conditions_request(
    a: &[&[f64]],
    b: &[f64],
    c: &[f64],
    tolerance: f64,
) -> OdeStabRequest {
    let a: Vec<Vec<f64>> = a.iter().map(|row| row.to_vec()).collect();
    OdeStabRequest {
        stability_coeffs: None,
        z_real: None,
        z_imag: None,
        lambda_fast: None,
        lambda_slow: None,
        step_constant: None,
        request_order_conditions: true,
        butcher_a: Some(a),
        butcher_b: Some(b.to_vec()),
        butcher_c: Some(c.to_vec()),
        order_tolerance: Some(tolerance),
    }
}

#[test]
fn classic_tableaus_reach_their_published_order() {
    // 显式 Euler：1 阶（τ2 起 violated）。
    let reading = evaluate_odestab(&serde_json::from_value(json!({
        "request_order_conditions": true,
        "butcher_a": [[0.0]], "butcher_b": [1.0], "butcher_c": [0.0],
        "order_tolerance": 1e-12
    })).unwrap()).unwrap();
    let conditions = reading.butcher_order_conditions.expect("已判定");
    assert_eq!(conditions.order, 1, "{conditions:#?}");
    assert_eq!(conditions.checked_up_to, 4);
    assert!(!conditions.conditions.iter().find(|r| r.tree == "τ2").unwrap().satisfied);

    // 中点法（RK2）：2 阶（τ3 起 violated）。
    let reading = evaluate_odestab(&serde_json::from_value(json!({
        "request_order_conditions": true,
        "butcher_a": [[0.0, 0.0], [0.5, 0.0]], "butcher_b": [0.0, 1.0],
        "butcher_c": [0.0, 0.5], "order_tolerance": 1e-12
    })).unwrap()).unwrap();
    assert_eq!(reading.butcher_order_conditions.expect("已判定").order, 2);

    // Kutta 三阶：3 阶。
    let reading = evaluate_odestab(&serde_json::from_value(json!({
        "request_order_conditions": true,
        "butcher_a": [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [-1.0, 2.0, 0.0]],
        "butcher_b": [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
        "butcher_c": [0.0, 0.5, 1.0], "order_tolerance": 1e-12
    })).unwrap()).unwrap();
    assert_eq!(reading.butcher_order_conditions.expect("已判定").order, 3);

    // 经典 RK4：4 阶全查（8 棵树全部判满）。
    let reading = evaluate_odestab(&serde_json::from_value(json!({
        "request_order_conditions": true,
        "butcher_a": [[0.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0],
                      [0.0, 0.5, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        "butcher_b": [1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0],
        "butcher_c": [0.0, 0.5, 0.5, 1.0], "order_tolerance": 1e-12
    })).unwrap()).unwrap();
    let conditions = reading.butcher_order_conditions.expect("已判定");
    assert_eq!(conditions.order, 4, "{conditions:#?}");
    assert!(conditions.conditions.iter().all(|r| r.satisfied), "{conditions:#?}");
    assert!(reading.status == "ready");
}

#[test]
fn a_perturbed_weight_drops_the_order_and_names_the_tree() {
    // RK4 的 b[1] 从 1/3 扰动：1–4 阶全部照旧满足的树与被破坏的树都必须点名。
    let reading = evaluate_odestab(&serde_json::from_value(json!({
        "request_order_conditions": true,
        "butcher_a": [[0.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0],
                      [0.0, 0.5, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        "butcher_b": [1.0 / 6.0, 0.32, 1.0 / 3.0, 1.0 / 6.0],
        "butcher_c": [0.0, 0.5, 0.5, 1.0], "order_tolerance": 1e-9
    })).unwrap()).unwrap();
    let conditions = reading.butcher_order_conditions.expect("已判定");
    assert!(conditions.order < 4, "{conditions:#?}");
    let violated: Vec<&str> = conditions
        .conditions
        .iter()
        .filter(|r| !r.satisfied)
        .map(|r| r.tree.as_str())
        .collect();
    assert!(!violated.is_empty(), "至少一棵树被点名");
}

#[test]
fn incomplete_or_broken_tableaus_are_named_not_guessed() {
    // 形状不符：Err 携带具名原因（与 stiffness_ratio 的 eigenvalue_invalid 同型）。
    let error = evaluate_odestab(&serde_json::from_value(json!({
        "request_order_conditions": true,
        "butcher_a": [[0.0, 0.0]], "butcher_b": [1.0], "butcher_c": [0.0],
        "order_tolerance": 1e-12
    })).unwrap()).unwrap_err();
    assert!(matches!(error, OdeStabError::Undetermined(ref reason) if reason.contains("tableau_shape_mismatch")), "{error:?}");

    // 缺容差：点名 order_tolerance，不预置阈值。
    let reading = evaluate_odestab(&serde_json::from_value(json!({
        "request_order_conditions": true,
        "butcher_a": [[0.0]], "butcher_b": [1.0], "butcher_c": [0.0]
    })).unwrap()).unwrap();
    assert_eq!(reading.status, "undetermined");
    assert!(reading.reason.unwrap().contains("order_tolerance"));

    // 非有限值：拒绝求值（JSON 层根本传不进 NaN/inf——JSON 无非有限数，
    // 这条守卫只对 Rust 直调方有意义，直接调判定核验证）。
    let error = crate::odestab::butcher_order_conditions(
        &[vec![0.0]], &[1.0], &[f64::NAN], 1e-12,
    ).unwrap_err();
    assert!(matches!(error, OdeStabError::Undetermined(ref reason) if reason.contains("tableau_non_finite")), "{error:?}");
    let error = crate::odestab::butcher_order_conditions(
        &[vec![0.0]], &[1.0], &[0.0], -1e-12,
    ).unwrap_err();
    assert!(matches!(error, OdeStabError::Undetermined(ref reason) if reason.contains("order_tolerance_invalid")), "{error:?}");
}
