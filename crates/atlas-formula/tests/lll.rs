//! K22 接入：LLL 逼近界公式（`formulas/lll.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（BKZ 启发式、实测缺陷、域外分支）由 `atlas-lll` 承担，
//! 此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn lll_bounds_are_the_lenstra_lenstra_lovasz_results() {
    assert!((scalar("lll_approximation_factor", &[Value::Scalar(3.0)]) - 2.0).abs() < 1e-15);
    assert!(
        (scalar("lll_orthogonality_defect", &[Value::Scalar(3.0)]) - 2.8284271247461903).abs()
            < 1e-15
    );
}

#[test]
fn bkz_bound_is_not_registered() {
    assert!(library().eval("lll_bkz_factor", &[]).is_none());
}
