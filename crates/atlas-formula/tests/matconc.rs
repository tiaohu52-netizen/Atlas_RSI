//! K20 接入：矩阵浓度公式（`formulas/matconc.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（界类型分派、空泛判定、域外分支）由 `atlas-matconc` 承担，
//! 此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn bernstein_tail_is_the_matrix_bernstein_bound() {
    let p = scalar(
        "matconc_bernstein",
        &[
            Value::Scalar(10.0),
            Value::Scalar(2.0),
            Value::Scalar(4.0),
            Value::Scalar(1.0),
        ],
    );
    let expected = 10.0 * (-(4.0f64) / (8.0 + 4.0 / 3.0)).exp();
    assert!((p - expected).abs() < 1e-15, "{p}");
}

#[test]
fn hoeffding_tail_is_the_matrix_hoeffding_bound() {
    let h = scalar(
        "matconc_hoeffding",
        &[Value::Scalar(5.0), Value::Scalar(3.0), Value::Scalar(9.0)],
    );
    assert!((h - 5.0 * (-2.0f64).exp()).abs() < 1e-15, "{h}");
}

#[test]
fn vacuity_check_is_not_registered() {
    assert!(library().eval("matconc_vacuous", &[]).is_none());
}
