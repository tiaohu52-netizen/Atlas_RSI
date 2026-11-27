//! K25 接入：PDE 稳定性公式（`formulas/pdestab.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（相容性、放大因子推导、域外分支）由 `atlas-pdestab` 承担，
//! 此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

/// 浮点断言统一按相对容差比较（ULP 级偏差不是公式错误）。
fn approx(actual: f64, expected: f64, tol: f64) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "expected {expected}, got {actual}（相对容差 {tol}）"
    );
}

#[test]
fn cfl_and_amplification_are_the_standard_criteria() {
    approx(
        scalar("pde_cfl", &[Value::Scalar(1.0), Value::Scalar(0.01), Value::Scalar(0.1)]),
        0.1,
        1e-12,
    );
    assert_eq!(scalar("pde_amplification_bound", &[Value::Scalar(1.5)]), 1.5);
}

#[test]
fn lax_equivalence_is_not_registered() {
    assert!(library().eval("pde_lax_equivalence", &[]).is_none());
}
