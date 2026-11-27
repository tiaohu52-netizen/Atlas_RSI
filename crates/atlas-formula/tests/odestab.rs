//! K24 接入：ODE 稳定性公式（`formulas/odestab.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（Butcher 阶条件、Horner 求值、半平面判据、域外分支）由
//! `atlas-odestab` 承担，此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn stiffness_and_step_laws_are_the_standard_results() {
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
fn butcher_order_conditions_are_not_registered() {
    assert!(library().eval("ode_butcher_order_conditions", &[]).is_none());
}
