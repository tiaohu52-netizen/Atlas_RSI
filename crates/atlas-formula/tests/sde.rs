//! K36 接入：SDE 公式（`formulas/sde.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（Talay–Tubaro 系数、非线性推广、域外分支）由 `atlas-sde` 承担，
//! 此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn sde_orders_are_the_standard_results() {
    assert_eq!(scalar("sde_em_strong_order", &[]), 0.5);
    assert_eq!(scalar("sde_em_weak_order", &[]), 1.0);
    assert_eq!(scalar("sde_milstein_strong_order", &[]), 1.0);
    assert!(
        (scalar("sde_em_ms_factor", &[Value::Scalar(-2.0), Value::Scalar(0.1), Value::Scalar(0.5)]) - 0.005)
            .abs() < 1e-15
    );
}

#[test]
fn talay_tubaro_is_not_registered() {
    assert!(library().eval("sde_talay_tubaro", &[]).is_none());
}
