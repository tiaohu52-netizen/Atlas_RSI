//! K31 接入：有限元公式（`formulas/fem.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（后验估计子常数、最佳逼近误差计算、域外分支）由 `atlas-fem`
//! 承担，此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn fem_laws_are_the_standard_results() {
    assert_eq!(scalar("fem_cea", &[Value::Scalar(2.0), Value::Scalar(0.01)]), 0.02);
    assert!(
        (scalar("fem_interpolation_order", &[Value::Scalar(0.1), Value::Scalar(1.0)]) - 0.01)
            .abs() < 1e-15
    );
    assert!(
        (scalar("fem_stiffness_condition", &[Value::Scalar(0.1)]) - 100.0).abs() < 1e-12
    );
}

#[test]
fn a_posteriori_estimator_constants_are_not_registered() {
    assert!(library().eval("fem_a_posteriori_reliability", &[]).is_none());
}
