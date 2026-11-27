//! K10 接入：迭代法收敛公式（`formulas/iterconv.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（方法分派、GMRES 不可算、域外分支）由 `atlas-iterconv` 承担，
//! 此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn stationary_rate_is_the_spectral_radius() {
    let rate = scalar("iter_conv_stationary_rate", &[Value::Scalar(0.5)]);
    assert!((rate - 0.5).abs() < 1e-15, "{rate}");
}

#[test]
fn sor_optimal_omega_is_youngs_formula() {
    let omega = scalar("iter_conv_sor_optimal_omega", &[Value::Scalar(0.5)]);
    assert!((omega - 1.0717967697244908).abs() < 1e-15, "{omega}");
}

#[test]
fn cg_rate_and_error_bound_are_hestenes_stiefel() {
    let rate = scalar("iter_conv_cg_rate", &[Value::Scalar(100.0)]);
    assert!((rate - 9.0 / 11.0).abs() < 1e-15, "{rate}");
    let bound = scalar(
        "iter_conv_cg_error_bound",
        &[Value::Scalar(1.0), Value::Scalar(9.0 / 11.0), Value::Scalar(10.0)],
    );
    assert!((bound - 0.26886126549862405).abs() < 1e-15, "{bound}");
}

#[test]
fn gmres_rate_is_not_registered() {
    assert!(library().eval("iter_conv_gmres_rate", &[]).is_none());
}
