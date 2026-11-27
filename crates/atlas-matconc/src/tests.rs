//! K20 接入测试：闭式参照全部手算（Tropp 矩阵 Bernstein / Hoeffding），独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::matconc::*;

fn request(body: serde_json::Value) -> MatConcRequest {
    serde_json::from_value(body).expect("deserialize request")
}

#[test]
fn bernstein_tail_matches_hand_value() {
    // d=10, t=2, σ²=4, R=1 ⇒ 10·exp(−4/(8 + 4/3))。
    let p = bernstein_failure(10, 2.0, 4.0, 1.0).unwrap();
    let expected = 10.0 * (-(4.0f64) / (8.0 + 4.0 / 3.0)).exp();
    assert!((p - expected).abs() < 1e-15, "{p} vs {expected}");
    // 指数 = −4/(8+4/3)。
    let exponent = -(4.0f64) / (8.0 + 4.0 / 3.0);
    assert!((exponent - (-(4.0f64) / (8.0 + 4.0 / 3.0))).abs() < 1e-15, "{exponent}");
}

#[test]
fn hoeffding_tail_matches_hand_value() {
    // d=5, t=3, Σ(b−a)²=9 ⇒ 5·exp(−2·9/9) = 5/e²。
    let p = hoeffding_failure(5, 3.0, 9.0).unwrap();
    assert!((p - 5.0 * (-2.0f64).exp()).abs() < 1e-15, "{p}");
}

#[test]
fn evaluate_paths_are_honest() {
    let reading = evaluate_matconc(&request(json!({
        "kind": "bernstein", "d": 10, "t": 2.0, "sigma_sq": 4.0, "r": 1.0
    })))
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.d, 10);
    assert!((reading.exponent - (-(4.0f64) / (8.0 + 4.0 / 3.0))).abs() < 1e-15);
    // 10·exp(−0.4286) ≈ 6.51 > 1 ⇒ 空泛。
    assert_eq!(reading.vacuous, true);

    // t=6 ⇒ 指数 −36/12 = −3 ⇒ 10·e⁻³ ≈ 0.4979 < 1（非空泛）。
    let reading = evaluate_matconc(&request(json!({
        "kind": "bernstein", "d": 10, "t": 6.0, "sigma_sq": 4.0, "r": 1.0
    })))
    .unwrap();
    assert_eq!(reading.vacuous, false, "{reading:#?}");
    assert!((reading.failure_probability - 10.0 * (-3.0f64).exp()).abs() < 1e-15);

    // t 太小 ⇒ 界空泛（≥ 1）。
    let reading = evaluate_matconc(&request(json!({
        "kind": "bernstein", "d": 100, "t": 0.01, "sigma_sq": 4.0, "r": 1.0
    })))
    .unwrap();
    assert_eq!(reading.vacuous, true, "{reading:#?}");

    // Hoeffding。
    let reading = evaluate_matconc(&request(json!({
        "kind": "hoeffding", "d": 5, "t": 3.0, "sum_range_sq": 9.0
    })))
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert!((reading.failure_probability - 5.0 * (-2.0f64).exp()).abs() < 1e-15);

    // 未知界类型。
    match evaluate_matconc(&request(json!({
        "kind": "chernoff", "d": 5, "t": 3.0
    }))) {
        Err(MatConcError::Undetermined(reason)) => {
            assert!(reason.contains("unknown_kind"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // t ≤ 0。
    match evaluate_matconc(&request(json!({
        "kind": "bernstein", "d": 5, "t": 0.0, "sigma_sq": 4.0, "r": 1.0
    }))) {
        Err(MatConcError::Undetermined(reason)) => {
            assert!(reason.contains("threshold_non_positive"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 缺 σ² / R。
    match evaluate_matconc(&request(json!({
        "kind": "bernstein", "d": 5, "t": 2.0
    }))) {
        Err(MatConcError::Missing(reason)) => assert!(reason.contains("sigma_sq"), "{reason}"),
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
    match evaluate_matconc(&request(json!({
        "kind": "bernstein", "d": 5, "t": 2.0, "sigma_sq": 4.0
    }))) {
        Err(MatConcError::Missing(reason)) => assert!(reason.contains("r:"), "{reason}"),
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
    // 缺 Σ(b−a)²。
    match evaluate_matconc(&request(json!({
        "kind": "hoeffding", "d": 5, "t": 2.0
    }))) {
        Err(MatConcError::Missing(reason)) => {
            assert!(reason.contains("sum_range_sq"), "{reason}")
        }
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
    let p = scalar(
        "matconc_bernstein",
        &[
            Value::Scalar(10.0),
            Value::Scalar(2.0),
            Value::Scalar(4.0),
            Value::Scalar(1.0),
        ],
    );
    let expected = 10.0 * (-(4.0f64) / (8.0 + 4.0 / 3.0)).exp();
    assert!((p - expected).abs() < 1e-15, "{p}");
    let h = scalar(
        "matconc_hoeffding",
        &[Value::Scalar(5.0), Value::Scalar(3.0), Value::Scalar(9.0)],
    );
    assert!((h - 5.0 * (-2.0f64).exp()).abs() < 1e-15, "{h}");
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let lib = library();
    for name in [
        "matconc_bernstein",
        "matconc_hoeffding",
        "matconc_bernstein_exponent",
        "matconc_hoeffding_exponent",
    ] {
        assert!(lib.get(name).is_some(), "绑定的公式必须可解析: {name}");
    }
    let reading = evaluate_matconc(&request(json!({
        "kind": "bernstein", "d": 10, "t": 6.0, "sigma_sq": 4.0, "r": 1.0
    })))
    .unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["failure_probability"].as_str(), Some("matconc_bernstein"));
    assert_eq!(bindings["exponent"].as_str(), Some("matconc_bernstein_exponent"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let formula_p = match lib
        .eval("matconc_bernstein", &[Value::Scalar(10.0), Value::Scalar(6.0), Value::Scalar(4.0), Value::Scalar(1.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("matconc_bernstein 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.failure_probability, formula_p, "生产值必须来自公式求值器");
    let formula_e = match lib
        .eval("matconc_bernstein_exponent", &[Value::Scalar(6.0), Value::Scalar(4.0), Value::Scalar(1.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("matconc_bernstein_exponent 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.exponent, formula_e);

    let reading = evaluate_matconc(&request(json!({
        "kind": "hoeffding", "d": 5, "t": 3.0, "sum_range_sq": 9.0
    })))
    .unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["failure_probability"].as_str(), Some("matconc_hoeffding"));
    assert_eq!(bindings["exponent"].as_str(), Some("matconc_hoeffding_exponent"));
    let formula_p = match lib
        .eval("matconc_hoeffding", &[Value::Scalar(5.0), Value::Scalar(3.0), Value::Scalar(9.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("matconc_hoeffding 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.failure_probability, formula_p);
}

#[test]
fn matconc_tails_match_independent_oracle_across_parameters() {
    // 手算闭式真值（Tropp / Hoeffding），不取自被测实现。
    // Bernstein：d=10, t=6, σ²=4, R=1 ⇒ 指数 −36/12 = −3 ⇒ 10·e⁻³。
    let p = bernstein_failure(10, 6.0, 4.0, 1.0).unwrap();
    assert!((p - 10.0 * (-3.0f64).exp()).abs() < 1e-15, "{p}");
    // Bernstein：d=2, t=2, σ²=1, R=0 ⇒ 指数 −4/2 = −2 ⇒ 2·e⁻²。
    let p = bernstein_failure(2, 2.0, 1.0, 0.0).unwrap();
    assert!((p - 2.0 * (-2.0f64).exp()).abs() < 1e-15, "{p}");
    // Hoeffding：d=5, t=3, Σ=9 ⇒ 指数 −2 ⇒ 5·e⁻²；d=1, t=1, Σ=2 ⇒ e⁻¹。
    let p = hoeffding_failure(5, 3.0, 9.0).unwrap();
    assert!((p - 5.0 * (-2.0f64).exp()).abs() < 1e-15, "{p}");
    let p = hoeffding_failure(1, 1.0, 2.0).unwrap();
    assert!((p - (-1.0f64).exp()).abs() < 1e-15, "{p}");
    // exponent 读数与手算指数一致。
    let reading = evaluate_matconc(&request(json!({
        "kind": "bernstein", "d": 10, "t": 6.0, "sigma_sq": 4.0, "r": 1.0
    })))
    .unwrap();
    assert!((reading.exponent - (-3.0)).abs() < 1e-15);
    let reading = evaluate_matconc(&request(json!({
        "kind": "hoeffding", "d": 5, "t": 3.0, "sum_range_sq": 9.0
    })))
    .unwrap();
    assert!((reading.exponent - (-2.0)).abs() < 1e-15);
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    assert!(matches!(bernstein_failure(0, 2.0, 4.0, 1.0), Err(MatConcError::Undetermined(_))));
    assert!(matches!(bernstein_failure(10, 0.0, 4.0, 1.0), Err(MatConcError::Undetermined(_))));
    assert!(matches!(bernstein_failure(10, 2.0, -1.0, 1.0), Err(MatConcError::Undetermined(_))));
    assert!(matches!(bernstein_failure(10, 2.0, 4.0, -1.0), Err(MatConcError::Undetermined(_))));
    assert!(matches!(hoeffding_failure(0, 3.0, 9.0), Err(MatConcError::Undetermined(_))));
    assert!(matches!(hoeffding_failure(5, 3.0, 0.0), Err(MatConcError::Undetermined(_))));
    // NaN/Inf 无法经 JSON 抵达（serde_json 映成 null）；直接调纯函数验有限性守卫。
    assert!(matches!(bernstein_failure(10, f64::NAN, 4.0, 1.0), Err(MatConcError::Undetermined(_))));
    assert!(matches!(hoeffding_failure(5, 3.0, f64::INFINITY), Err(MatConcError::Undetermined(_))));
    // 退化 σ²=0 且 R=0 ⇒ 公式分母为 0 ⇒ 如实 undetermined，不回退手写。
    assert!(matches!(bernstein_failure(10, 2.0, 0.0, 0.0), Err(MatConcError::Undetermined(_))));
}
