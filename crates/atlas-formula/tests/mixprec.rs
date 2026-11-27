//! K18 接入：混合精度迭代精化公式（`formulas/mixprec.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（精度选择、完整三精度定理界、域外分支）由 `atlas-mixprec`
//! 承担，此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn convergence_factor_is_kappa_times_unit_roundoff() {
    let rho = scalar(
        "mixprec_convergence_factor",
        &[Value::Scalar(1e3), Value::Scalar(1e-4)],
    );
    assert!((rho - 0.1).abs() < 1e-15, "{rho}");
}

#[test]
fn fixed_point_is_the_geometric_limit() {
    // 1e3·1e-8/(1−0.1) = 1.1111111111111112e-5。
    let fixed = scalar(
        "mixprec_fixed_point",
        &[Value::Scalar(1e3), Value::Scalar(1e-4), Value::Scalar(1e-8)],
    );
    assert!((fixed - 1.1111111111111112e-5).abs() < 1e-20, "{fixed}");
}

#[test]
fn required_precision_is_the_target_over_kappa() {
    let required = scalar(
        "mixprec_required_precision",
        &[Value::Scalar(1e4), Value::Scalar(0.5)],
    );
    assert!((required - 5e-5).abs() < 1e-18, "{required}");
}

#[test]
fn precision_selection_and_theorem_bound_are_not_registered() {
    for name in ["mixprec_select_precision", "mixprec_carson_higham_three_precision"] {
        assert!(library().eval(name, &[]).is_none(), "{name} 不应被登记");
    }
}
