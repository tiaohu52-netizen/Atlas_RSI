//! K11 接入：特征值条件数 / 伪谱 / 非正规性公式（`formulas/eig.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（矩阵求逆、谱范数、预解范数、幂有界性、域外分支）
//! 由 `atlas-eig` 承担，此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn condition_number_is_the_reciprocal_inner_product() {
    // κ = 1/|yᵀx|。
    let kappa = scalar("eig_condition_number", &[Value::Scalar(0.1)]);
    assert!((kappa - 10.0).abs() < 1e-15, "{kappa}");
    let one = scalar("eig_condition_number", &[Value::Scalar(1.0)]);
    assert!((one - 1.0).abs() < 1e-15, "{one}");
}

#[test]
fn bauers_fike_bound_is_kappa_times_perturbation() {
    let bound = scalar(
        "eig_bauers_fike_bound",
        &[Value::Scalar(10.0), Value::Scalar(0.01)],
    );
    assert!((bound - 0.1).abs() < 1e-15, "{bound}");
}

#[test]
fn departure_from_normality_is_henrici() {
    // D_F = sqrt(3 − 2) = 1。
    let value = scalar(
        "eig_departure_from_normality",
        &[Value::Scalar(3.0), Value::Scalar(2.0)],
    );
    assert!((value - 1.0).abs() < 1e-15, "{value}");
    // 正规矩阵 ⇒ 0。
    let zero = scalar(
        "eig_departure_from_normality",
        &[Value::Scalar(2.0), Value::Scalar(2.0)],
    );
    assert!(zero.abs() < 1e-15, "{zero}");
}

#[test]
fn matrix_inverse_and_resolvent_are_not_registered() {
    for name in ["eig_resolvent_norm", "eig_pseudospectrum_member", "eig_power_growth"] {
        assert!(library().eval(name, &[]).is_none(), "{name} 不应被登记");
    }
}
