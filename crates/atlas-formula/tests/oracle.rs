//! K46 接入：公式（`formulas/oracle.atlas`）是数据。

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
    approx(scalar("oracle_nonsmooth", &[Value::Scalar(0.1)]), 100.0, 1e-12);
    approx(scalar("oracle_smooth", &[Value::Scalar(100.0), Value::Scalar(0.1)]), 10.0 * 10.0f64.ln(), 1e-12);}
