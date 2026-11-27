//! K26 接入：求积误差公式（`formulas/quad.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（Peano 核、ρ 的求解、域外分支）由 `atlas-quad` 承担，
//! 此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn quadrature_laws_are_the_standard_results() {
    assert_eq!(scalar("quad_gauss_exactness", &[Value::Scalar(3.0)]), 5.0);
    assert!(
        (scalar("quad_spectral_error_bound", &[Value::Scalar(1.0), Value::Scalar(2.0), Value::Scalar(3.0)]) - 1.0 / 64.0)
            .abs() < 1e-15
    );
}

#[test]
fn peano_and_euler_maclaurin_are_not_registered() {
    for name in ["quad_peano_remainder", "quad_euler_maclaurin"] {
        assert!(library().eval(name, &[]).is_none(), "{name} 不应被登记");
    }
}
