//! K16 接入：LP 复杂度公式（`formulas/lpcomplex.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（Renegar 条件数、平滑分析、域外分支）由 `atlas-lpcomplex`
//! 承担，此处不冒充已登记。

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
fn lp_complexity_laws_are_the_published_bounds() {
    approx(scalar("lp_klee_minty", &[Value::Scalar(3.0)]), 8.0, 1e-12);
    approx(
        scalar("lp_interior_point", &[Value::Scalar(16.0), Value::Scalar(2.0)]),
        8.0,
        1e-12,
    );
    assert!(
        (scalar("lp_duality_gap", &[Value::Scalar(10.0), Value::Scalar(9.5)]) - 0.5).abs()
            < 1e-15
    );
}

#[test]
fn renegar_condition_number_is_not_registered() {
    assert!(library().eval("lp_renegar_condition", &[]).is_none());
}
