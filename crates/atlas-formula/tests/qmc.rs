//! K27 接入：QMC 差异度公式（`formulas/qmc.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（Roth 下界、点集构造、变差计算、域外分支）由 `atlas-qmc` 承担，
//! 此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn discrepancy_laws_are_the_standard_results() {
    assert_eq!(
        scalar("qmc_koksma_hlawka", &[Value::Scalar(2.0), Value::Scalar(0.1)]),
        0.2
    );
    assert_eq!(scalar("qmc_mc_rate", &[Value::Scalar(100.0)]), 0.1);
    let sob = scalar("qmc_sobol_discrepancy", &[Value::Scalar(100.0), Value::Scalar(2.0)]);
    assert!((sob - (2.0f64 * (100.0f64).ln().ln()).exp() / 100.0).abs() < 1e-15);
}

#[test]
fn roth_lower_bound_is_not_registered() {
    assert!(library().eval("qmc_roth_lower_bound", &[]).is_none());
}
