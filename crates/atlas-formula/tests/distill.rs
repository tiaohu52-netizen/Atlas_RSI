//! K78 接入：公式（`formulas/distill.atlas`）是数据。

use atlas_formula::{library, Value};

/// 浮点断言统一按相对容差比较（ULP 级偏差不是公式错误）。
fn approx(actual: f64, expected: f64, tol: f64) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "expected {expected}, got {actual}（相对容差 {tol}）"
    );
}

#[test]
fn formula_rows_are_registered() {
    let lib = library();
    let scalar = |name: &str, args: &[Value]| -> f64 {
        match lib.eval(name, args).unwrap().unwrap() {
            Value::Scalar(value) => value,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    approx(scalar("distill_error", &[Value::Scalar(0.1), Value::Scalar(0.2)]), 0.3, 1e-12);}

#[test]
fn temperature_scaling_is_the_reciprocal() {
    let lib = library();
    let scalar = |name: &str, args: &[Value]| -> f64 {
        match lib.eval(name, args).unwrap().unwrap() {
            Value::Scalar(value) => value,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    approx(scalar("distill_temperature_scaling", &[Value::Scalar(2.0)]), 0.5, 1e-12);
    approx(scalar("distill_temperature_scaling", &[Value::Scalar(4.0)]), 0.25, 1e-12);
}
