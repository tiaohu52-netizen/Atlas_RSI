//! K33 接入：协方差收缩公式（`formulas/covshrink.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（QuEST 非线性收缩、Bickel–Levina 阈值率、S/F 构造、域外分支）由
//! `atlas-covshrink` 承担，此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn shrinkage_and_mp_edge_are_the_standard_results() {
    assert_eq!(
        scalar("covshrink_lw_intensity", &[Value::Scalar(1.0), Value::Scalar(4.0)]),
        0.25
    );
    assert_eq!(
        scalar("covshrink_mp_edge", &[Value::Scalar(100.0), Value::Scalar(100.0)]),
        4.0
    );
}

#[test]
fn nonlinear_shrinkage_is_not_registered() {
    assert!(library().eval("covshrink_nonlinear_quest", &[]).is_none());
}
